//! Single-particle free fall under constant gravity using `VelocityVerletPlugin`.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{Atom, ParticleSimScheduleSet};
use soil_verlet::VelocityVerletPlugin;

const G: f64 = -9.81;

// Overwrite rather than += because AtomPlugin's force-zeroing is not registered.
fn gravity(mut atoms: ResMut<Atom>) {
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let m = atoms.mass[i];
        atoms.force[i] = [0.0, 0.0, m * G];
    }
}

fn main() {
    let mut app = App::new();

    let mut atoms = Atom::new();
    atoms.dt = 1e-3;
    // SAFETY: No AtomData columns are registered, so pushing directly preserves row alignment.
    unsafe { atoms.push_test_atom(0, [0.0, 0.0, 10.0], 0.1, 2.0) };
    atoms.vel[0] = [0.0, 0.0, 5.0];
    // Prime F(0) because VelocityVerlet's first half-kick runs before Force on step 1.
    atoms.force[0] = [0.0, 0.0, atoms.mass[0] * G];
    // SAFETY: No AtomData columns are registered, so pushing directly preserves row alignment.
    unsafe { atoms.push_test_atom(1, [1.0, 0.0, 10.0], 0.1, 1.0) };
    atoms.inv_mass[1] = 0.0;
    // SAFETY: Matches the 2 pushed local atoms and 0 ghosts.
    unsafe { atoms.set_layout_unchecked(2, 0, 2) };

    app.add_resource(atoms);
    app.add_update_system(gravity, ParticleSimScheduleSet::Force);
    app.add_plugins(VelocityVerletPlugin::new());
    app.organize_systems();

    let nsteps = 1000;
    for _ in 0..nsteps {
        app.run();
    }

    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let dt = 1e-3;
    let t = nsteps as f64 * dt;

    let z0 = 10.0;
    let v0 = 5.0;
    let expected_z = z0 + v0 * t + 0.5 * G * t * t;
    let expected_vz = v0 + G * t;

    let got_z = atoms.pos[0][2];
    let got_vz = atoms.vel[0][2];
    println!("t = {t}: z = {got_z:.6} (expected {expected_z:.6}), vz = {got_vz:.6}");

    assert!(
        (got_z - expected_z).abs() < 1e-9,
        "free-fall z should match the exact parabola"
    );
    assert!(
        (got_vz - expected_vz).abs() < 1e-9,
        "free-fall vz should match the exact line"
    );

    assert_eq!(atoms.pos[1], [1.0, 0.0, 10.0], "inv_mass=0 atom is pinned");
    println!("pinned atom stayed at {:?}", atoms.pos[1]);
    println!("OK");
}
