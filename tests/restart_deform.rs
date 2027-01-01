//! A run resumed in the middle of a deformation must continue like the uninterrupted one.
//!
//! Deformation runs on one rank only, and MPI allows calls from one thread only, so this needs a
//! build without MPI: `cargo test --no-default-features --features precision-double`.
#![cfg(not(feature = "mpi_backend"))]

use std::path::{Path, PathBuf};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    Atom, AtomDataRegistry, AtomPlugin, CommunicationPlugin, Config, Domain, DomainPlugin, Input,
    NeighborPlugin, ParticleStore, Real, RunPlugin, ScheduleSetupSet, DOMAIN_READ_INPUT,
};
use soil_deform::DeformPlugin;
use soil_print::PrintPlugin;
use soil_verlet::VelocityVerletPlugin;

const ATOMS: u32 = 60;
const HALF: usize = 300;
/// A third of an interrupted stage.
const PART: usize = 200;
const TOLERANCE: f64 = if cfg!(feature = "precision-double") {
    1e-11
} else {
    1e-4
};

const SHEAR: &str = r#"xy = { style = "erate", rate = 0.8 }"#;
const SQUEEZE: &str =
    r#"x = { style = "erate", rate = -0.1 }, z = { style = "vel", velocity = 0.3 }"#;
const RAMP: &str = r#"y = { style = "final", lo = 0.2, hi = 3.5 }"#;

/// Unwrapped position and velocity by tag, the box, its tilt and the speed of its y faces.
#[derive(Debug, PartialEq)]
struct State {
    atoms: Vec<([f64; 3], [f64; 3])>,
    domain: [[f64; 3]; 4],
}

fn new_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("restart_deform_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn stage(steps: usize, deform: &str, more: &str) -> String {
    format!("[[run]]\nsteps = {steps}\nthermo = 1000\ndeform = {{ {deform} }}\n{more}\n")
}

fn build(x_high: &str, dir: &Path, restart: &str, stages: &str) -> App {
    let mut app = App::new();
    app.add_resource(Config::from_str(&format!(
        "[domain]\n{x_high}\ny_high = 4.0\nz_high = 4.0\n\
         [neighbor]\nskin_fraction = 1.3\n[restart]\n{restart}\n{stages}"
    )));
    app.add_resource(Input {
        filename: String::new(),
        output_dir: Some(dir.to_string_lossy().into_owned()),
    });
    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PrintPlugin)
        .add_plugins(DeformPlugin);
    app.add_setup_system(
        (|mut atoms: ResMut<Atom>,
          registry: Res<AtomDataRegistry>,
          manager: Res<SchedulerManager>| {
            if manager.index > 0 {
                return;
            }
            atoms.dt = 0.005;
            for tag in 0..ATOMS {
                ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(u64::from(ATOMS))
                    .unwrap();
                let i = tag as usize;
                let part = |factor: f64| (f64::from(tag) + 0.5) * factor % 1.0;
                atoms.tag[i] = tag;
                atoms.pos[i] = [0.7549, 0.5698, 0.3141].map(|f| (4.0 * part(f)) as Real);
                atoms.vel[i] = [0.4302, 0.8191, 0.2718].map(|f| (3.0 * part(f) - 1.5) as Real);
                atoms.cutoff_radius[i] = 0.2;
            }
        })
        .after(DOMAIN_READ_INPUT),
        ScheduleSetupSet::Setup,
    );
    app
}

fn run(dir: &Path, restart: &str, stages: &str) -> State {
    run_in_box("x_high = 4.0", dir, restart, stages)
}

fn run_in_box(x_high: &str, dir: &Path, restart: &str, stages: &str) -> State {
    let mut app = build(x_high, dir, restart, stages);
    app.start();
    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let domain = app.get_resource_ref::<Domain>().unwrap();
    #[allow(clippy::unnecessary_cast)]
    let real = |v: [Real; 3]| v.map(|x| x as f64);
    let mut rows = vec![([0.0; 3], [0.0; 3]); ATOMS as usize];
    assert_eq!(atoms.nlocal(), ATOMS);
    for i in 0..ATOMS as usize {
        let (mut pos, image) = (real(atoms.pos[i]), atoms.image[i].map(f64::from));
        for d in 0..3 {
            pos[d] += image[d] * domain.size[d];
        }
        pos[0] += image[1] * domain.tilt[0];
        rows[atoms.tag[i] as usize] = (pos, real(atoms.vel[i]));
    }
    State {
        atoms: rows,
        domain: [
            domain.boundaries_low,
            domain.boundaries_high,
            domain.tilt,
            domain.boundary_vel,
        ],
    }
}

fn assert_same(resumed: &State, expected: &State, what: &str) {
    let close = |a: &[f64; 3], b: &[f64; 3]| (0..3).all(|d| (a[d] - b[d]).abs() < TOLERANCE);
    for (a, b) in resumed.domain.iter().zip(&expected.domain) {
        assert!(close(a, b), "{what}: box {a:?}, expected {b:?}");
    }
    for (tag, (a, b)) in resumed.atoms.iter().zip(&expected.atoms).enumerate() {
        assert!(
            close(&a.1, &b.1),
            "{what}: velocity of {tag}: {a:?}, expected {b:?}"
        );
        assert!(
            close(&a.0, &b.0),
            "{what}: position of {tag}: {a:?}, expected {b:?}"
        );
    }
}

const READ: &str = "read = true";
const SAVE: &str = "save_at_end = true";

/// Runs `stages` as a run that is killed after step `last`, so that its checkpoint is the newest.
fn run_until(last: usize, dir: &Path, restart: &str, stages: &str) {
    run(dir, &format!("{restart}\ninterval = {last}"), stages);
    let newest = format!("restart_{last}_");
    for file in std::fs::read_dir(dir.join("restart")).unwrap().flatten() {
        if !file.file_name().to_string_lossy().starts_with(&newest) {
            std::fs::remove_file(file.path()).unwrap();
        }
    }
    assert_eq!(std::fs::read_dir(dir.join("restart")).unwrap().count(), 1);
}

/// Compares `before` + a stage of `3 * PART` steps + `after` with a run that is killed twice in
/// that stage.
fn check(name: &str, before: &str, deform: &str, after: &str) {
    for format in ["bincode", "json"] {
        let dir = new_dir(&format!("{name}_{format}"));
        let write = format!("format = \"{format}\"");
        let read = format!("{write}\n{READ}");
        let left = |parts: usize| stage(parts * PART, deform, "") + after;
        let expected = run(&dir, &write, &format!("{before}{}", left(3)));
        let done = before.matches("[[run]]").count() * HALF;
        run_until(
            done + PART - 1,
            &dir,
            &write,
            &format!("{before}{}", left(3)),
        );
        let once = run(&dir, &read, &left(2));
        assert_same(&once, &expected, &format!("{name} {format}, killed once"));
        run_until(done + 2 * PART - 1, &dir, &read, &left(2));
        let twice = run(&dir, &read, &left(1));
        assert_same(&twice, &expected, &format!("{name} {format}, killed twice"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn a_shear_continues() {
    check("shear", "", SHEAR, "");
}

#[test]
fn a_shear_after_another_deformation_continues() {
    let before = stage(HALF, SQUEEZE, "") + &stage(HALF, SHEAR, "");
    let faster = SHEAR.replace("0.8", "1.7");
    check("second_shear", &before, &faster, &stage(HALF, SHEAR, ""));
}

#[test]
fn a_change_of_the_box_size_continues() {
    check("squeeze", "", SQUEEZE, "");
    check("ramp", "", RAMP, "");
    check("both", "", &format!("{SHEAR}, {RAMP}"), "");
}

#[test]
fn a_pause_keeps_the_state_of_the_shear() {
    for (name, deform) in [("pause", SHEAR), ("pause_of_size", SQUEEZE)] {
        check(name, &stage(HALF, deform, ""), "", &stage(HALF, deform, ""));
    }
}

#[test]
fn a_stage_made_longer_continues() {
    for deform in [SHEAR, SQUEEZE] {
        let dir = new_dir("longer");
        let expected = run(&dir, "", &stage(900, deform, ""));
        run_until(199, &dir, "", &stage(400, deform, ""));
        // From here on, 900 steps in all.
        run_until(599, &dir, READ, &stage(700, deform, ""));
        let resumed = run(&dir, READ, &stage(300, deform, ""));
        assert_same(&resumed, &expected, deform);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// Rates with many digits, of which some change in their last bit if JSON is read inexactly.
#[test]
fn a_json_checkpoint_continues_every_stage() {
    for k in 0..40 {
        let rate = -(3.5 + 0.1 * (f64::from(k) * 0.754877666).sin() / 3.0) / 31.7;
        let deform = format!("y = {{ style = \"erate\", rate = {rate} }}");
        let dir = new_dir("digits");
        let write = "format = \"json\"";
        let expected = run(&dir, write, &stage(30, &deform, ""));
        run_until(9, &dir, write, &stage(30, &deform, ""));
        let read = format!("{write}\n{READ}");
        run_until(19, &dir, &read, &stage(20, &deform, ""));
        let resumed = run(&dir, &read, &stage(10, &deform, ""));
        assert_same(&resumed, &expected, &deform);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn a_checkpoint_at_the_end_of_a_stage_starts_the_next_one() {
    for (first, next) in [
        (SHEAR, SHEAR),
        (SQUEEZE, SQUEEZE),
        (SQUEEZE, SHEAR),
        (SHEAR, RAMP),
    ] {
        let dir = new_dir("end");
        let second = stage(HALF, next, "");
        let expected = run(&dir, "", &(stage(HALF, first, "") + &second));
        run(&dir, "", &stage(HALF, first, "save_at_end = true"));
        let resumed = run(&dir, "read = true", &second);
        assert_same(&resumed, &expected, &format!("{first} then {next}"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// Writes a checkpoint after a stage with `deform` and removes what older versions did not save.
fn older_checkpoint(dir: &Path, deform: &str) {
    let write = "format = \"json\"";
    run(dir, write, &stage(HALF, deform, "save_at_end = true"));
    for file in std::fs::read_dir(dir.join("restart")).unwrap().flatten() {
        let text = std::fs::read_to_string(file.path()).unwrap();
        let (older, _) = text.split_once(",\"values\":").expect("the last field");
        std::fs::write(file.path(), format!("{older}}}")).unwrap();
    }
}

#[test]
fn an_older_checkpoint_is_refused_only_when_a_shear_would_follow() {
    let dir = new_dir("older");
    older_checkpoint(&dir, "");
    let read = "format = \"json\"\nread = true";
    let refused = std::panic::catch_unwind(|| run(&dir, read, &stage(HALF, SHEAR, "")));
    let message = *refused.unwrap_err().downcast::<&str>().unwrap();
    assert!(
        message.contains("an older version of SOIL wrote it"),
        "{message}"
    );

    // As the message advises: a stage without deformation first.
    let mut resumed = run(&dir, read, &(stage(1, "", "") + &stage(HALF, SHEAR, "")));
    let whole = stage(HALF, "", "") + &stage(1, "", "") + &stage(HALF, SHEAR, "");
    let mut continuous = run(&dir, "", &whole);
    // Older checkpoints hold no image flags.
    for state in [&mut resumed, &mut continuous] {
        state.atoms.iter_mut().for_each(|atom| atom.0 = [0.0; 3]);
    }
    assert_same(&resumed, &continuous, "older");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_box_that_the_config_changes_stays_as_configured() {
    let dir = new_dir("config_box");
    run(&dir, "", &stage(HALF, SQUEEZE, SAVE));
    let resumed = run_in_box("x_high = 6.0", &dir, READ, &stage(1, "", ""));
    let [low, high, ..] = resumed.domain;
    assert_eq!((low[0], high[0]), (0.0, 6.0), "changed");
    assert!((low[2] + 0.225).abs() < TOLERANCE && (high[2] - 4.225).abs() < TOLERANCE);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_changed_box_is_deformed_from_its_new_size() {
    let dir = new_dir("changed_squeeze");
    run_until(PART - 1, &dir, "", &stage(3 * PART, SQUEEZE, ""));
    let wider = "x_high = 6.0";
    // Each face moves by half of the 5 % that the length shrinks by.
    let expected = [6.0 * 0.025, 6.0 * 0.975];
    let resumed = run_in_box(wider, &dir, READ, &stage(PART / 2, SQUEEZE, ""));
    let [low, high, ..] = resumed.domain;
    for (x, expected) in [low[0], high[0]].into_iter().zip(expected) {
        assert!(
            (x - expected).abs() < 1.0e-9 + TOLERANCE,
            "{low:?} {high:?}"
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_shear_goes_on_from_its_tilt_in_a_changed_box() {
    // The tilt grows with the height and wraps at the length of the box.
    for size in ["x_high = 6.0", "x_high = 4.0\ny_low = -2.0"] {
        let dir = new_dir("changed_shear");
        run_until(PART - 1, &dir, "", &stage(3 * PART, SHEAR, ""));
        let resumed = run_in_box(size, &dir, READ, &stage(PART / 2, SHEAR, ""));
        let [low, high, tilt, _] = resumed.domain;
        // 200 steps in the old box, which is 4 long and high, and 100 in the new one.
        let old = 0.8 * 1.0 * 4.0_f64;
        let new = old - 4.0 * (old / 4.0).round() + 0.8 * 0.5 * (high[1] - low[1]);
        let length = high[0] - low[0];
        let expected = new - length * (new / length).round();
        assert!(
            (tilt[0] - expected).abs() < 1.0e-9,
            "{size}: {} {expected}",
            tilt[0]
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
