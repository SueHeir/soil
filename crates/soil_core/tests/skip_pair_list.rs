//! Leaving out the pair list must change nothing else about a rebuild.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    classify_boundary_atoms, Atom, AtomDataRegistry, AtomPlugin, CommResource, CommState,
    CommunicationPlugin, Config, DomainPlugin, Neighbor, NeighborPlugin, ParticleSimScheduleSet,
    ParticleStore, Real, SingleProcessComm, SkipPairListPlugin,
};

const BOX: f64 = 6.0;
const ATOMS: usize = 120;
const STEPS: usize = 60;

/// Reads the pair list and says so.
struct PairReader;

impl Plugin for PairReader {
    fn requires(&self) -> Vec<&str> {
        vec!["neighbor_list"]
    }

    fn build(&self, _app: &mut App) {}
}

/// Everything a step leaves behind except the pair list.
#[derive(Debug, PartialEq)]
struct Step {
    rebuilt: bool,
    counts: (u32, u32, usize),
    atoms: Vec<(u32, [Real; 3])>,
    bins: [Vec<u32>; 4],
    bin_pos: Vec<[f64; 3]>,
    build_pos: Vec<[f64; 3]>,
    build_radius: Vec<f64>,
    uniform_cutoff_sq: Option<f64>,
}

type Pairs = Vec<(usize, usize)>;

#[allow(clippy::unnecessary_cast)]
fn app(neighbor: &str, plugins: impl FnOnce(&mut App)) -> App {
    let mut app = App::new();
    app.add_resource(Config::from_str(&format!(
        "[domain]\nx_high = {BOX:?}\ny_high = {BOX:?}\nz_high = {BOX:?}\n\
         boundary_z = \"fixed\"\n[neighbor]\nskin_fraction = 1.3\n{neighbor}\n"
    )));
    app.add_plugins(AtomPlugin).add_plugins(DomainPlugin);
    plugins(&mut app);
    app.add_plugins(CommunicationPlugin);
    app.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    app.add_setup_system(
        |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            for i in 0..ATOMS {
                ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(ATOMS as u64)
                    .expect("seed atom");
                // Clear of the fixed upper face, onto which single precision could round.
                let unit = |k: f64| 0.999 * (i as f64 * k).fract();
                atoms.tag[i] = i as u32;
                atoms.pos[i] = [0.618, 0.755, 0.570].map(|k| (BOX * unit(k)) as Real);
                atoms.vel[i] = [0.35, 0.71, 0.13].map(|k| (0.1 * (unit(k) - 0.5)) as Real);
                atoms.vel[i][2] = 0.0;
                atoms.cutoff_radius[i] = 0.5;
            }
        },
        ScheduleSetupSet::Setup,
    );
    app.add_update_system(
        |mut atoms: ResMut<Atom>| {
            for i in 0..atoms.nlocal() as usize {
                for k in 0..3 {
                    let v = atoms.vel[i][k];
                    atoms.pos[i][k] += v;
                }
            }
        },
        ParticleSimScheduleSet::InitialIntegration,
    );
    app
}

fn trace(neighbor: &str, plugins: impl FnOnce(&mut App)) -> (Vec<Step>, Vec<Pairs>) {
    let mut app = app(neighbor, plugins);
    let rebuilt = Arc::new(Mutex::new(false));
    let sink = Arc::clone(&rebuilt);
    app.add_update_system(
        move |state: Res<CurrentState<CommState>>| {
            *sink.lock().unwrap() = state.0 == CommState::FullRebuild;
        },
        ParticleSimScheduleSet::PreNeighbor,
    );
    let out = Arc::new(Mutex::new((Vec::new(), Vec::new())));
    let sink = Arc::clone(&out);
    app.add_update_system(
        move |atoms: Res<Atom>, neighbor: Res<Neighbor>| {
            let mut out = sink.lock().unwrap();
            out.0.push(Step {
                rebuilt: *rebuilt.lock().unwrap(),
                counts: (atoms.nlocal(), atoms.nghost(), neighbor.steps_since_build),
                atoms: atoms
                    .tag
                    .iter()
                    .copied()
                    .zip(atoms.pos.iter().copied())
                    .collect(),
                bins: [
                    neighbor.bin_start.clone(),
                    neighbor.bin_sorted_atoms.clone(),
                    neighbor.bin_atom_cell.clone(),
                    neighbor.bin_atom_sorted_idx.clone(),
                ],
                bin_pos: neighbor.bin_sorted_pos.clone(),
                build_pos: neighbor.last_build_pos.clone(),
                build_radius: neighbor.last_build_radius.clone(),
                uniform_cutoff_sq: neighbor.cached_uniform_cutoff_sq,
            });
            if neighbor.has_pair_list() {
                out.1
                    .push(neighbor.pairs(atoms.nlocal() as usize).collect());
            } else {
                assert!(neighbor.neighbor_offsets.is_empty());
                assert!(neighbor.neighbor_indices.is_empty());
            }
        },
        ParticleSimScheduleSet::Force,
    );
    app.try_prepare().expect("setup");
    for _ in 0..STEPS {
        app.run();
    }
    let out = std::mem::take(&mut *out.lock().unwrap());
    out
}

fn with_list(app: &mut App) {
    app.add_plugins(NeighborPlugin);
}

fn bins_only(app: &mut App) {
    app.add_plugins(SkipPairListPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(SkipPairListPlugin);
}

fn skipping_the_list_leaves_every_step_otherwise_identical() {
    for neighbor in [
        "every = 1",
        "every = 0\nsort_every = 7",
        "every = 0\nsort_every = 0",
        "every = 5\nnewton = false",
    ] {
        let (full, pairs) = trace(neighbor, with_list);
        let (bins, no_pairs) = trace(neighbor, bins_only);
        assert!(full == bins, "{neighbor}: rebuild state differs");
        assert!(pairs.iter().any(|p| !p.is_empty()) && no_pairs.is_empty());
        assert!(full.iter().all(|step| step.counts.0 as usize == ATOMS));
        let rebuilds = full.iter().filter(|step| step.rebuilt).count();
        assert!(rebuilds > 1, "{neighbor}: only {rebuilds} rebuilds");
    }
}

fn a_plugin_that_requires_the_list_gets_it_in_any_order() {
    let neighbor = "every = 0\nsort_every = 7";
    let expected = trace(neighbor, with_list);
    let before = trace(neighbor, |app| {
        app.add_plugins(NeighborPlugin)
            .add_plugins(PairReader)
            .add_plugins(SkipPairListPlugin);
    });
    let after = trace(neighbor, |app| {
        app.add_plugins(NeighborPlugin)
            .add_plugins(SkipPairListPlugin)
            .add_plugins(PairReader);
    });
    assert!(expected == before && expected == after);
}

fn reading_a_skipped_list_panics_with_the_remedy() {
    let readers: [fn(&Neighbor, usize); 3] = [
        |neighbor, nlocal| assert!(neighbor.pairs(nlocal).next().is_some()),
        |neighbor, _| assert!(neighbor.pairs(0).next().is_none()),
        |neighbor, nlocal| drop(classify_boundary_atoms(neighbor, nlocal)),
    ];
    for reader in readers {
        let mut app = app("every = 1", bins_only);
        app.add_update_system(
            move |atoms: Res<Atom>, neighbor: Res<Neighbor>| {
                reader(&neighbor, atoms.nlocal() as usize);
            },
            ParticleSimScheduleSet::Force,
        );
        app.try_prepare().expect("setup");
        let panic = catch_unwind(AssertUnwindSafe(|| {
            app.run();
        }))
        .expect_err("a skipped list must not be readable");
        let message = panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap();
        assert!(
            message.contains("SkipPairListPlugin") && message.contains("Plugin::requires"),
            "{message}"
        );
    }
}

fn an_app_set_up_without_the_choice_keeps_the_list() {
    let mut app = app("every = 1", bins_only);
    app.prepare();
    app.run();
    let neighbor = app.get_resource_ref::<Neighbor>().unwrap();
    assert!(neighbor.has_pair_list() && neighbor.pairs(ATOMS).next().is_some());
}

fn skipping_without_a_neighbor_plugin_is_reported() {
    let mut app = App::new();
    app.add_plugins(SkipPairListPlugin);
    let error = app.try_prepare().err().expect("NeighborPlugin is missing");
    assert!(
        error.to_string().contains("needs NeighborPlugin"),
        "{error}"
    );
}

/// One test, because MPI allows only one thread to build apps.
#[test]
#[cfg_attr(miri, ignore = "slow, and has no unsafe code of its own")]
fn skip_pair_list() {
    skipping_the_list_leaves_every_step_otherwise_identical();
    a_plugin_that_requires_the_list_gets_it_in_any_order();
    reading_a_skipped_list_panics_with_the_remedy();
    an_app_set_up_without_the_choice_keeps_the_list();
    skipping_without_a_neighbor_plugin_is_reported();
}
