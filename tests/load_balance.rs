//! Load balancing must never move a border further than one rank can hand over its particles.
//!
//! Every case runs in its own process, because MPI allows calls from one thread only.

use std::process::{Command, Output};
use std::sync::{Mutex, PoisonError};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    Atom, AtomDataRegistry, AtomPlugin, CommResource, CommunicationPlugin, Config, Domain,
    DomainPlugin, LoadBalancePlugin, NeighborPlugin, ParticleSimScheduleSet, ParticleStore, Real,
    RunPlugin, ScheduleSetupSet, DOMAIN_READ_INPUT,
};
use soil_verlet::VelocityVerletPlugin;

const CASE: &str = "LOAD_BALANCE_CASE";
const ATOMS: usize = 600;
const STEPS: usize = 300;
const SIZE: f64 = 10.0;

/// Start of a cloud of particles in lengths of the box, its width, and its speed.
const CLOUDS: [(f64, f64, f64); 6] = [
    (0.60, 0.10, 0.0),
    (0.02, 0.10, 0.0),
    (0.90, 0.08, 0.0),
    (0.00, 0.55, 0.0),
    (0.10, 0.20, 6.0),
    (0.70, 0.20, -6.0),
];

/// Tilt factors of the tilted box in lengths of the box.
const TILT: [f64; 3] = [0.4, 0.3, -0.2];

/// Neighbor setting of most cases, as skin factor and cutoff radius.
const SKIN: &str = "1.5 0.1";

/// Largest share of the particles that one rank holds at the end.
fn run(case: &str) -> f64 {
    let output = launch(case);
    let text = String::from_utf8_lossy(&output.stdout);
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{case}: {errors}");
    let (_, share) = text.split_once("SHARE ").expect("the result of rank 0");
    share.split_whitespace().next().unwrap().parse().unwrap()
}

/// Runs the case "ranks along x, along y, boundary, cloud, steps between balancing, skin, radius".
fn launch(case: &str) -> Output {
    static ONE_MPIRUN: Mutex<()> = Mutex::new(());
    let _one = ONE_MPIRUN.lock().unwrap_or_else(PoisonError::into_inner);
    let mut grid = case.split(' ').map_while(|n| n.parse::<usize>().ok());
    let ranks = grid.next().unwrap() * grid.next().unwrap();
    Command::new("mpirun")
        .args(["--oversubscribe", "-n", &ranks.to_string()])
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", "child", "--ignored", "--nocapture"])
        .env(CASE, case)
        .output()
        .expect("mpirun")
}

fn check(ranks: usize, grid_y: usize) {
    for boundary in ["periodic", "fixed", "tilted"] {
        for (cloud, (_, _, speed)) in CLOUDS.into_iter().enumerate() {
            if boundary == "fixed" && speed != 0.0 {
                continue;
            }
            for every in [1, 20] {
                let share = run(&format!(
                    "{ranks} {grid_y} {boundary} {cloud} {every} {SKIN}"
                ));
                let even = 1.0 / (ranks * grid_y) as f64;
                assert!(
                    share < 1.35 * even,
                    "{ranks} ranks, {boundary}, cloud {cloud}, every {every}: one rank holds {share}"
                );
            }
        }
    }
}

#[test]
fn two_ranks_share_a_cloud() {
    check(2, 1);
}

#[test]
fn three_ranks_share_a_cloud() {
    check(3, 1);
}

#[test]
fn four_ranks_share_a_cloud() {
    check(4, 1);
}

#[test]
fn three_by_two_ranks_share_a_cloud() {
    check(3, 2);
}

/// A wide skin is safe while the narrowest rank is wider than the motion it allows.
#[test]
fn a_wide_skin_loses_no_particle() {
    for cloud in [4, 5] {
        for every in [1, 50] {
            run(&format!("4 1 periodic {cloud} {every} 3.0 0.1"));
        }
    }
}

/// Here a particle may move by 1.4 before a rebuild, and a rank may be 1.25 wide.
#[test]
fn a_skin_wider_than_the_narrowest_rank_is_refused() {
    let output = launch("4 1 periodic 4 50 3.0 0.7");
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success() && errors.contains("use a smaller skin_fraction"),
        "{errors}"
    );
    run("2 1 periodic 4 50 3.0 0.7");
}

#[test]
#[ignore = "started by the other tests"]
fn child() {
    let case = std::env::var(CASE).expect("started by the other tests");
    let case: Vec<&str> = case.split(' ').collect();
    let (boundary, every) = (case[2], case[4].parse().unwrap());
    let (start, width, speed) = CLOUDS[case[3].parse::<usize>().unwrap()];
    let tilted = boundary == "tilted";
    let boundary = if tilted { "periodic" } else { boundary };
    let (skin, radius) = (case[5], case[6].parse::<f64>().unwrap());
    let mut app = App::new();
    app.add_resource(Config::from_str(&format!(
        "[domain]\nx_high = {SIZE:?}\ny_high = {SIZE:?}\nz_high = {SIZE:?}\n\
         boundary_x = \"{boundary}\"\n\
         [comm]\nprocessors_x = {}\nprocessors_y = {}\nprocessors_z = 1\n\
         [neighbor]\nskin_fraction = {skin}\n[run]\nsteps = {STEPS}\nthermo = 0\n",
        case[0], case[1]
    )));
    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(LoadBalancePlugin { every, nbins: 128 });
    app.add_setup_system(
        (move |mut atoms: ResMut<Atom>,
               registry: Res<AtomDataRegistry>,
               mut domain: ResMut<Domain>| {
            atoms.dt = 0.005;
            if tilted {
                domain.triclinic = true;
                domain.tilt = TILT.map(|tilt| tilt * SIZE);
            }
            for tag in 0..ATOMS {
                let part = |factor: f64| (tag as f64 + 0.5) * factor % 1.0;
                let pos = [start + width * part(0.7549), part(0.5698), part(0.3141)];
                let pos = if tilted {
                    domain.lamda2x(pos)
                } else {
                    pos.map(|x| x * SIZE)
                };
                let pos = pos.map(|x| x as Real);
                if !domain.owns(pos.map(f64::from)) {
                    continue;
                }
                ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(ATOMS as u64)
                    .unwrap();
                let i = atoms.len() - 1;
                atoms.tag[i] = tag as u32;
                atoms.pos[i] = pos;
                atoms.vel[i] = [speed, 0.5 * part(0.8191), 0.0].map(|v| v as Real);
                atoms.cutoff_radius[i] = radius as Real;
            }
        })
        .after(DOMAIN_READ_INPUT),
        ScheduleSetupSet::Setup,
    );
    app.add_update_system(
        |atoms: Res<Atom>, comm: Res<CommResource>, mut step: Local<usize>| {
            *step += 1;
            let here = f64::from(atoms.nlocal());
            assert_eq!(comm.all_reduce_sum_f64(here), ATOMS as f64, "{}", *step);
            if *step == STEPS {
                let most = -comm.all_reduce_min_f64(-here);
                if comm.rank() == 0 {
                    println!("SHARE {}", most / ATOMS as f64);
                }
            }
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();
}
