//! MPI restart test: a resumed run must keep every contact, whatever its config inserts.

use std::{
    any::TypeId,
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use rand::{rngs::StdRng, Rng, SeedableRng};
use soil_core::{
    finalize_mpi, Atom, AtomDataRegistry, AtomPlugin, CommResource, CommunicationPlugin, Config,
    Domain, DomainPlugin, Input, Neighbor, NeighborPlugin, ParticleSimScheduleSet, ParticleStore,
    RunPlugin, ScheduleSetupSet, DOMAIN_READ_INPUT,
};
use soil_print::PrintPlugin;
use soil_verlet::VelocityVerletPlugin;

const BOX: f64 = 12.0;
const ATOMS: usize = 240;
const RADIUS: f64 = 0.5;
const STIFFNESS: f64 = 50.0;
/// Steps before the checkpoint, and again after it.
const STEPS: usize = 100;
const TOLERANCE: f64 = 1e-9;

#[derive(Clone, Copy, Debug)]
struct Case {
    decomp: [i32; 3],
    /// Smallest bin width; the contact cutoff is 1.2.
    bin_size: f64,
    /// Halo width requested by a plugin before the neighbor setup.
    requested_halo: f64,
}

fn linear_repulsion(mut atoms: ResMut<Atom>, neighbor: Res<Neighbor>) {
    for (i, j) in neighbor.pairs(atoms.nlocal() as usize) {
        let d: [f64; 3] = std::array::from_fn(|k| atoms.pos[j][k] - atoms.pos[i][k]);
        let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
        let overlap = 2.0 * RADIUS - r;
        if overlap > 0.0 {
            for (k, dk) in d.iter().enumerate() {
                let force = STIFFNESS * overlap * dk / r;
                atoms.force[i][k] -= force;
                atoms.force[j][k] += force;
            }
        }
    }
}

fn build(case: Case, dir: &Path, read: bool, insert: bool) -> App {
    let Case {
        decomp: [px, py, pz],
        bin_size,
        requested_halo,
    } = case;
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
skin_fraction = 1.2
bin_size = {bin_size:?}
every = 1
check = false
sort_every = 0

[restart]
interval = {}
read = {read}
"#,
        if read { 0 } else { STEPS }
    )));
    app.add_resource(Input {
        filename: "restart-contacts.toml".to_string(),
        output_dir: Some(dir.to_string_lossy().into_owned()),
    });
    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PrintPlugin);
    app.add_setup_system(
        (move |mut atoms: ResMut<Atom>,
               registry: Res<AtomDataRegistry>,
               mut domain: ResMut<Domain>| {
            domain.ghost_cutoff = domain.ghost_cutoff.max(requested_halo);
            atoms.dt = 5e-3;
            let mut rng = StdRng::seed_from_u64(20261231);
            for tag in 0..if insert { ATOMS } else { 0 } {
                let pos: [f64; 3] = std::array::from_fn(|_| rng.random_range(0.0..BOX));
                let vel = std::array::from_fn(|_| rng.random_range(-2.0..2.0));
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
                atoms.vel[i] = vel;
                atoms.mass[i] = 1.0;
                atoms.inv_mass[i] = 1.0;
                atoms.cutoff_radius[i] = RADIUS;
            }
        })
        .after(DOMAIN_READ_INPUT),
        ScheduleSetupSet::Setup,
    );
    app.add_update_system(linear_repulsion, ParticleSimScheduleSet::Force);
    app.prepare();
    app
}

/// Position and velocity of every atom by tag, and the contact cutoff and halo in use.
struct State {
    atoms: Vec<f64>,
    cutoff: f64,
    halo: f64,
}

fn state(app: &App) -> State {
    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let comm = app.get_resource_ref::<CommResource>().unwrap();
    let mut local = vec![0.0; 6 * ATOMS];
    for i in 0..atoms.nlocal() as usize {
        let row = 6 * atoms.tag[i] as usize;
        local[row..row + 3].copy_from_slice(&atoms.pos[i]);
        local[row + 3..row + 6].copy_from_slice(&atoms.vel[i]);
    }
    State {
        atoms: local
            .into_iter()
            .map(|x| comm.all_reduce_sum_f64(x))
            .collect(),
        cutoff: app
            .get_resource_ref::<Neighbor>()
            .unwrap()
            .cached_max_cutoff,
        halo: app.get_resource_ref::<Domain>().unwrap().ghost_cutoff,
    }
}

fn run(mut app: App, steps: usize) -> State {
    for _ in 0..steps {
        app.run();
    }
    state(&app)
}

fn compare(resumed: &State, full: &State) -> Result<(), String> {
    let worst = resumed
        .atoms
        .iter()
        .zip(&full.atoms)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    if worst > TOLERANCE || (resumed.cutoff, resumed.halo) != (full.cutoff, full.halo) {
        return Err(format!(
            "position or velocity error {worst:.1e}, contact cutoff {} and halo {}, not {} and {}",
            resumed.cutoff, resumed.halo, full.cutoff, full.halo
        ));
    }
    Ok(())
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
    let dir = std::env::temp_dir().join(format!("soil_restart_contacts_{id}"));
    (comm.rank(), comm.size(), dir)
}

fn main() -> ExitCode {
    let (rank, size, root) = world();
    let decomp = match size {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        size => panic!("restart_contacts runs on 1, 2 or 4 ranks, not {size}"),
    };
    let mut failures = 0;
    // Bins below and above the contact cutoff, and a halo that a plugin widened.
    for (index, (bin_size, requested_halo)) in
        [(0.3, 0.0), (3.0, 0.0), (0.3, 2.5)].into_iter().enumerate()
    {
        let case = Case {
            decomp,
            bin_size,
            requested_halo,
        };
        let dir = root.join(index.to_string());
        let full = run(build(case, &dir, false, true), 2 * STEPS);
        // Leave only the checkpoint in the middle of the run.
        for entry in fs::read_dir(dir.join("restart")).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let own = name.contains(&format!("_rank{rank}."));
            if own && !name.starts_with(&format!("restart_{STEPS}_")) {
                fs::remove_file(path).unwrap();
            }
        }
        for insert in [true, false] {
            let resumed = run(build(case, &dir, true, insert), STEPS - 1);
            let outcome = compare(&resumed, &full);
            failures += usize::from(outcome.is_err());
            if rank == 0 {
                let result =
                    outcome.map_or_else(|error| format!("FAIL {error}:"), |()| "ok  ".into());
                println!("RESULT {result} {case:?}, resumed config inserts atoms: {insert}");
            }
        }
    }
    if rank == 0 {
        let _ = fs::remove_dir_all(&root);
        println!("RESULT {failures} failing cases on {size} ranks");
    }
    finalize_mpi();
    if failures == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
