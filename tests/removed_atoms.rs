//! Atoms that leave the box through a fixed face are reported once, with the total over all ranks.

use std::process::Command;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    Atom, AtomDataRegistry, AtomPlugin, CommunicationPlugin, Config, Domain, DomainPlugin, Input,
    NeighborPlugin, ParticleStore, Real, RunPlugin, ScheduleSetupSet, DOMAIN_READ_INPUT,
};
use soil_print::PrintPlugin;
use soil_verlet::VelocityVerletPlugin;

const CASE: &str = "REMOVED_ATOMS_CASE";
const RANKS: &str = "REMOVED_ATOMS_RANKS";

/// The reports of a run of `case` on `ranks` ranks.
fn reports(case: &str, ranks: usize) -> Vec<String> {
    let output = Command::new("mpirun")
        .args(["--oversubscribe", "-n", &ranks.to_string()])
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", "child", "--ignored", "--nocapture"])
        .env(CASE, case)
        .env(RANKS, ranks.to_string())
        .output()
        .expect("mpirun");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{case} on {ranks}: {stderr}");
    let lines = stderr.lines().filter(|line| line.contains("fixed face"));
    lines.map(str::to_owned).collect()
}

fn check(case: &str, expected: &[&str]) {
    for ranks in [1, 2, 4] {
        assert_eq!(reports(case, ranks), expected, "{case} on {ranks} ranks");
    }
}

#[test]
fn atoms_that_leave_on_several_ranks_are_reported_once_as_a_total() {
    check(
        "leaving",
        &["soil: 8 atoms left the box through a fixed face up to step 20 and were removed; later ones are not reported"],
    );
}

#[test]
fn an_atom_outside_at_the_start_is_reported_with_the_first_output() {
    check(
        "outside",
        &["soil: 1 atom left the box through a fixed face up to step 0 and was removed; later ones are not reported"],
    );
}

#[test]
fn nothing_is_reported_when_no_atom_is_removed() {
    check("resting", &[]);
    check("periodic", &[]);
}

/// Two rows of eight atoms along x, next to both y faces.
#[test]
#[ignore = "started by the other tests"]
fn child() {
    let case = std::env::var(CASE).expect("started by the other tests");
    let ranks = std::env::var(RANKS).unwrap();
    let boundary = if case == "periodic" {
        "periodic"
    } else {
        "fixed"
    };
    let mut app = App::new();
    app.add_resource(Config::from_str(&format!(
        "[domain]\nx_high = 16.0\ny_high = 8.0\nz_high = 8.0\nboundary_y = \"{boundary}\"\n\
         [comm]\nprocessors_x = {ranks}\nprocessors_y = 1\nprocessors_z = 1\n\
         [neighbor]\nskin_fraction = 1.2\n[run]\nsteps = 60\nthermo = 20\n"
    )));
    app.add_resource(Input {
        filename: String::new(),
        output_dir: None,
    });
    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PrintPlugin);
    app.add_setup_system(
        (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>, domain: Res<Domain>| {
            atoms.dt = 0.01;
            for tag in 0..16_u32 {
                let x = f64::from(tag % 8) * 2.0 + 1.0;
                let up = tag >= 8;
                if x < domain.sub_domain_low[0] || x >= domain.sub_domain_high[0] {
                    continue;
                }
                ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(16)
                    .expect("seed atom");
                let i = atoms.len() - 1;
                let y = if up { 7.0 } else { 1.0 };
                let outside = case == "outside" && tag == 3;
                atoms.tag[i] = tag;
                atoms.pos[i] = [x, if outside { -0.5 } else { y }, 4.0].map(|v| v as Real);
                // The upper row has left at step 10 to 15, the lower one at step 40.
                let speed = match (case.as_str(), up) {
                    ("resting" | "outside", _) => 0.0,
                    (_, true) => 10.0,
                    (_, false) => -2.5,
                };
                atoms.vel[i][1] = speed;
                atoms.cutoff_radius[i] = 0.5;
            }
        })
        .after(DOMAIN_READ_INPUT),
        ScheduleSetupSet::Setup,
    );
    app.start();
}
