//! MPI restart test: static group membership must survive migration, a restart and config edits.

use std::{
    any::TypeId,
    fs,
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    process::ExitCode,
};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    finalize_mpi, Atom, AtomDataRegistry, AtomPlugin, CommResource, CommunicationPlugin, Config,
    Domain, DomainPlugin, GroupPlugin, GroupRegistry, Input, NeighborPlugin, ParticleStore,
    RunPlugin, ScheduleSetupSet, DOMAIN_READ_INPUT,
};
use soil_print::PrintPlugin;
use soil_verlet::VelocityVerletPlugin;

const BOX: f64 = 12.0;
const ATOMS: usize = 240;
const STEPS: usize = 40;

const TYPED: &str = "[[group]]\nname = \"typed\"\ntype = [0]\n";

/// A static group spanning `[low, high)` of the box height.
fn slab(name: &str, low: f64, high: f64) -> String {
    format!(
        "[[group]]\nname = \"{name}\"\nregion = {{ type = \"block\", min = [-99, {low:?}, -99], max = [99, {high:?}, 99] }}\ndynamic = false\n"
    )
}

#[derive(Clone, Copy, Debug)]
enum Layout {
    /// Atoms everywhere, moving in all directions.
    Spread,
    /// Atoms in the lower half of x, moving in y and z, so some ranks stay empty.
    HalfEmpty,
}

#[derive(Clone, Copy)]
struct Setup {
    layout: Layout,
    decomp: [i32; 3],
    print_first: bool,
}

/// Low-discrepancy position of atom `tag`.
fn start_position(layout: Layout, tag: usize) -> [f64; 3] {
    let unit = [0.754877666, 0.569840291, 0.362437105].map(|g: f64| (g * (tag + 1) as f64) % 1.0);
    let width = match layout {
        Layout::Spread => BOX,
        Layout::HalfEmpty => 0.5 * BOX - 0.1,
    };
    [width * unit[0], BOX * unit[1], BOX * unit[2]]
}

fn start_velocity(layout: Layout, tag: usize) -> [f64; 3] {
    let v = [
        (tag % 7) as f64 - 3.0,
        (tag % 5) as f64 - 2.0,
        (tag % 3) as f64 - 1.0,
    ];
    match layout {
        Layout::Spread => v,
        Layout::HalfEmpty => [0.0, v[1], v[2]],
    }
}

fn build(setup: Setup, dir: &Path, read: bool, groups: &str) -> App {
    let Setup {
        layout,
        decomp: [px, py, pz],
        print_first,
    } = setup;
    let format = if print_first { "json" } else { "bincode" };
    let mut app = App::new();
    app.add_resource(Config::from_str(&format!(
        r#"
[domain]
x_high = {BOX:?}
y_high = {BOX:?}
z_high = {BOX:?}

[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[neighbor]
skin_fraction = 1.3

[restart]
interval = {}
format = "{format}"
read = {read}

{groups}"#,
        if read { 0 } else { 1 }
    )));
    app.add_resource(Input {
        filename: "group-restart.toml".to_string(),
        output_dir: Some(dir.to_string_lossy().into_owned()),
    });
    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(VelocityVerletPlugin::new());
    if print_first {
        app.add_plugins(PrintPlugin).add_plugins(GroupPlugin);
    } else {
        app.add_plugins(GroupPlugin).add_plugins(PrintPlugin);
    }
    app.add_setup_system(
        (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>, domain: Res<Domain>| {
            atoms.dt = 0.02;
            // A restarted run takes its atoms from the checkpoint only.
            for tag in 0..if read { 0 } else { ATOMS } {
                let pos = start_position(layout, tag);
                if (0..3).any(|d| {
                    pos[d] < domain.sub_domain_low[d] || pos[d] >= domain.sub_domain_high[d]
                }) {
                    continue;
                }
                ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(ATOMS as u64)
                    .expect("seed atom");
                let i = atoms.len() - 1;
                atoms.tag[i] = tag as u32;
                atoms.pos[i] = pos;
                atoms.vel[i] = start_velocity(layout, tag);
                atoms.cutoff_radius[i] = 0.5;
            }
        })
        .after(DOMAIN_READ_INPUT),
        ScheduleSetupSet::Setup,
    );
    app
}

fn sum(app: &App, local: f64) -> f64 {
    app.get_resource_ref::<CommResource>()
        .unwrap()
        .all_reduce_sum_f64(local)
}

fn local_tags(app: &App) -> Vec<u32> {
    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let mut tags = atoms.tag[..atoms.nlocal() as usize].to_vec();
    tags.sort_unstable();
    tags
}

/// Height of every atom, indexed by tag and known to every rank.
fn heights(app: &App) -> Vec<f64> {
    let mut local = vec![0.0; ATOMS];
    {
        let atoms = app.get_resource_ref::<Atom>().unwrap();
        for i in 0..atoms.nlocal() as usize {
            local[atoms.tag[i] as usize] = atoms.pos[i][1];
        }
    }
    local.into_iter().map(|y| sum(app, y)).collect()
}

/// Number of atoms, over all ranks, that are lost or whose membership differs from `expected`.
fn wrong_members(app: &App, name: &str, expected: &[bool]) -> f64 {
    let (wrong, count) = {
        let atoms = app.get_resource_ref::<Atom>().unwrap();
        let groups = app.get_resource_ref::<GroupRegistry>().unwrap();
        let mask = &groups.expect(name).mask;
        let nlocal = atoms.nlocal() as usize;
        assert_eq!(mask.len(), nlocal);
        let wrong = (0..nlocal).filter(|&i| mask[i] != expected[atoms.tag[i] as usize]);
        (wrong.count(), nlocal)
    };
    sum(app, wrong as f64) + (sum(app, count as f64) - ATOMS as f64).abs()
}

fn within(heights: &[f64], low: f64, high: f64) -> Vec<bool> {
    heights.iter().map(|y| (low..=high).contains(y)).collect()
}

struct Written {
    /// Heights when the groups were defined and when the checkpoint was written.
    start: Vec<f64>,
    end: Vec<f64>,
    migrated: bool,
    empty_ranks: f64,
}

fn write(setup: Setup, dir: &Path, groups: &str) -> Written {
    let mut app = build(setup, dir, false, groups);
    app.prepare();
    let start = heights(&app);
    let tags = local_tags(&app);
    for _ in 0..STEPS {
        app.run();
    }
    let end_tags = local_tags(&app);
    Written {
        start,
        end: heights(&app),
        migrated: sum(&app, f64::from(tags != end_tags)) > 0.0,
        empty_ranks: sum(&app, f64::from(end_tags.is_empty())),
    }
}

/// Group name and the membership of every atom, indexed by tag.
type Expected = (&'static str, Vec<bool>);

/// Restarts with `groups` and checks `expected` at the first step and after further migration.
fn restart(setup: Setup, dir: &Path, groups: &str, expected: &[Expected]) -> Result<(), String> {
    catch_unwind(AssertUnwindSafe(|| {
        let mut app = build(setup, dir, true, groups);
        app.prepare();
        for step in 0..STEPS {
            app.run();
            for (name, members) in expected {
                let wrong = wrong_members(&app, name, members);
                if wrong > 0.0 {
                    return Err(format!("step {step}: {wrong} wrong members in '{name}'"));
                }
            }
        }
        Ok(())
    }))
    .unwrap_or_else(|panic| {
        Err(panic
            .downcast::<String>()
            .map_or_else(|_| "panic".to_string(), |message| *message))
    })
}

struct Harness {
    rank: i32,
    failures: usize,
}

impl Harness {
    fn report(&mut self, label: &str, outcome: Result<(), String>) {
        match outcome {
            Ok(()) if self.rank == 0 => println!("RESULT ok   {label}"),
            Ok(()) => {}
            Err(error) => {
                self.failures += 1;
                println!("RESULT FAIL {label}, rank {}: {error}", self.rank);
            }
        }
    }
}

fn run_setup(setup: Setup, root: &Path, size: i32, harness: &mut Harness) {
    let full = root.join("full");
    let bare = root.join("bare");
    let low = slab("low", 2.0, 5.0);
    let high = slab("high", 7.0, 10.0);
    let run = write(setup, &full, &[low.as_str(), &high].concat());
    let bare_run = write(setup, &bare, "");
    let saved_low = within(&run.start, 2.0, 5.0);
    let saved_high = within(&run.start, 7.0, 10.0);
    let label = |case: &str| {
        let order = if setup.print_first { "json" } else { "bincode" };
        format!("{:?} {:?} {order}: {case}", setup.decomp, setup.layout)
    };

    let half_empty = matches!(setup.layout, Layout::HalfEmpty);
    let may_migrate = setup.decomp[1] > 1 || (setup.decomp[0] > 1 && !half_empty);
    let exercised = if may_migrate && !run.migrated {
        Err("no atom changed rank".to_string())
    } else if half_empty && setup.decomp[0] > 1 && run.empty_ranks == 0.0 {
        Err("no rank is empty".to_string())
    } else if saved_low == within(&run.end, 2.0, 5.0) {
        Err("no atom crossed the edge of the region".to_string())
    } else {
        Ok(())
    };
    harness.report(&label("the run exercises the case"), exercised);

    let cases: [(&str, &Path, String, Vec<Expected>); 6] = [
        (
            "unchanged groups",
            &full,
            [low.as_str(), &high].concat(),
            vec![("low", saved_low.clone()), ("high", saved_high.clone())],
        ),
        (
            "reordered groups behind a new type group",
            &full,
            [TYPED, &high, &low].concat(),
            vec![("low", saved_low.clone()), ("high", saved_high.clone())],
        ),
        (
            "one group removed, one added first",
            &full,
            [slab("new", 1.0, 4.0).as_str(), &high].concat(),
            vec![
                ("new", within(&run.end, 1.0, 4.0)),
                ("high", saved_high.clone()),
            ],
        ),
        (
            "changed region",
            &full,
            [low.as_str(), &slab("high", 6.0, 9.0)].concat(),
            vec![
                ("low", saved_low.clone()),
                ("high", within(&run.end, 6.0, 9.0)),
            ],
        ),
        (
            "all static groups removed",
            &full,
            TYPED.to_string(),
            vec![("typed", vec![true; ATOMS])],
        ),
        (
            "checkpoint without membership",
            &bare,
            low.clone(),
            vec![("low", within(&bare_run.end, 2.0, 5.0))],
        ),
    ];
    for (case, dir, groups, expected) in &cases {
        harness.report(&label(case), restart(setup, dir, groups, expected));
    }

    if size > 1 {
        mix_checkpoints(&full, &bare, harness.rank, size - 1);
        let refused = match restart(setup, &full, &low, &[]) {
            Err(error) if error.contains("static region group 'low'") => Ok(()),
            Err(error) => Err(format!("unhelpful error: {error}")),
            Ok(()) => Err("accepted".to_string()),
        };
        harness.report(&label("ranks that disagree are refused"), refused);
    }
}

/// Replaces the checkpoints of rank `victim` in `into` with those in `from`.
fn mix_checkpoints(into: &Path, from: &Path, rank: i32, victim: i32) {
    if rank != victim {
        return;
    }
    for entry in fs::read_dir(from.join("restart")).unwrap() {
        let name = entry.unwrap().file_name();
        if name.to_string_lossy().contains(&format!("_rank{victim}.")) {
            fs::copy(
                from.join("restart").join(&name),
                into.join("restart").join(&name),
            )
            .unwrap();
        }
    }
}

/// This rank, the rank count and a scratch directory shared by all ranks.
fn world() -> (i32, i32, PathBuf) {
    let mut app = App::new();
    app.add_resource(Config::from_str(""));
    app.add_plugins(CommunicationPlugin);
    let cell = app.resource_cell(TypeId::of::<CommResource>()).unwrap();
    let comm = cell.borrow();
    let comm = comm.downcast_ref::<CommResource>().unwrap();
    let own_id = if comm.rank() == 0 {
        f64::from(std::process::id())
    } else {
        0.0
    };
    let id = comm.all_reduce_sum_f64(own_id);
    let dir = std::env::temp_dir().join(format!("soil_group_restart_{id}"));
    (comm.rank(), comm.size(), dir)
}

fn barrier() {
    let mut app = App::new();
    app.add_resource(Config::from_str(""));
    app.add_plugins(CommunicationPlugin);
    app.get_resource_ref::<CommResource>().unwrap().barrier();
}

fn main() -> ExitCode {
    let (rank, size, root) = world();
    let decomps: &[[i32; 3]] = match size {
        1 => &[[1, 1, 1]],
        2 => &[[2, 1, 1], [1, 2, 1]],
        4 => &[[2, 2, 1], [1, 4, 1]],
        size => panic!("group_restart runs on 1, 2 or 4 ranks, not {size}"),
    };
    let mut harness = Harness { rank, failures: 0 };
    let mut index = 0;
    for &decomp in decomps {
        for layout in [Layout::Spread, Layout::HalfEmpty] {
            for print_first in [false, true] {
                let setup = Setup {
                    layout,
                    decomp,
                    print_first,
                };
                index += 1;
                run_setup(setup, &root.join(index.to_string()), size, &mut harness);
            }
        }
    }
    barrier();
    if rank == 0 {
        let _ = fs::remove_dir_all(&root);
        println!("RESULT {} failing cases on {size} ranks", harness.failures);
    }
    finalize_mpi();
    if harness.failures == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
