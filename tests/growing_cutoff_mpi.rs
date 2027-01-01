//! Growth on one rank must widen every halo, including across an empty subdomain.

#![cfg(feature = "mpi_backend")]

use std::process::Command;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    Atom, AtomDataRegistry, AtomPlugin, CommResource, CommunicationPlugin, Config, Domain,
    DomainPlugin, Neighbor, NeighborPlugin, ParticleStore, Real, DOMAIN_READ_INPUT,
};

const CHILD: &str = "SOIL_GROWING_CUTOFF_RANKS";

fn run_rank(ranks: &str) {
    let mut app = App::new();
    app.add_resource(Config::from_str(&format!(
        r#"
[domain]
x_high = 12.0
y_high = 16.0
z_high = 16.0
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"
[comm]
processors_x = {ranks}
processors_y = 1
processors_z = 1
[neighbor]
skin_fraction = 1.0
[run]
steps = 2
"#
    )));
    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(soil_core::RunPlugin);
    let comm = app.get_resource_ref::<CommResource>().unwrap();
    // A line break first: the output of another rank may have left its line open.
    println!("\nrank-test size={}", comm.size());
    drop(comm);
    app.add_setup_system(
        (|mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>, domain: Res<Domain>| {
            // On four ranks the entire interval [3, 6) is empty.
            for (tag, x, y) in [(0, 2.9, 8.0), (1, 6.1, 7.25), (2, 6.1, 8.75)] {
                if x < domain.sub_domain_low[0] || x >= domain.sub_domain_high[0] {
                    continue;
                }
                let i = atoms.len();
                ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(3)
                    .unwrap();
                atoms.tag[i] = tag;
                atoms.pos[i] = [x as Real, y, 8.0];
                atoms.cutoff_radius[i] = 0.5;
            }
        })
        .after(DOMAIN_READ_INPUT),
        ScheduleSetupSet::Setup,
    );
    let mut grow = false;
    app.add_update_system(
        move |mut atoms: ResMut<Atom>| {
            if grow {
                for i in 0..atoms.nlocal() as usize {
                    if atoms.tag[i] == 0 {
                        atoms.cutoff_radius[i] = 3.0;
                    }
                }
            }
            grow = true;
        },
        soil_core::ParticleSimScheduleSet::InitialIntegration,
    );
    app.start();
    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let neighbor = app.get_resource_ref::<Neighbor>().unwrap();
    let domain = app.get_resource_ref::<Domain>().unwrap();
    println!(
        "\ncutoffs {} {} {}",
        neighbor.cached_max_cutoff, neighbor.ghost_cutoff, domain.ghost_cutoff
    );
    for (i, j) in neighbor.pairs(atoms.nlocal() as usize) {
        let (a, b) = (atoms.tag[i], atoms.tag[j]);
        println!("\npair {} {}", a.min(b), a.max(b));
    }
}

#[test]
fn growing_cutoff_across_ranks() {
    if let Ok(ranks) = std::env::var(CHILD) {
        return run_rank(&ranks);
    }
    let mut reference = Vec::new();
    let mut cutoffs = Vec::new();
    for n in [1, 2, 4] {
        let output = Command::new("mpirun")
            .args(["--timeout", "60", "--oversubscribe", "-np", &n.to_string()])
            .arg(std::env::current_exe().unwrap())
            .arg("--nocapture")
            .env(CHILD, n.to_string())
            .output()
            .expect("mpirun");
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(
            output.status.success(),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut pairs = Vec::new();
        let mut sizes = Vec::new();
        for line in stdout.lines() {
            if line.starts_with("rank-test size=") {
                println!("{line}");
                sizes.push(line);
            } else if line.starts_with("cutoffs ") {
                cutoffs.push(line.to_owned());
            } else if line.starts_with("pair ") {
                pairs.push(line.to_owned());
            }
        }
        assert_eq!(sizes, vec![format!("rank-test size={n}"); n]);
        pairs.sort();
        if n == 1 {
            reference = pairs;
        } else {
            assert_eq!(pairs, reference, "{n} ranks");
        }
    }
    assert_eq!(cutoffs, vec!["cutoffs 6 6 6"; 7]);
    assert_eq!(reference, ["pair 0 1", "pair 0 2"]);
}
