//! Lennard-Jones dimer relaxing across a periodic boundary to `r_min = 2^(1/6)σ`, `U = -ε`.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    register_atom_data, Atom, AtomData, AtomDataRegistry, AtomPlugin, CommunicationPlugin, Config,
    Domain, DomainPlugin, Neighbor, NeighborPlugin, ParticleSimScheduleSet,
};
use soil_derive::AtomData;
use soil_verlet::VelocityVerletPlugin;

const EPSILON: f64 = 1.0;
const SIGMA: f64 = 1.0;
const CUTOFF: f64 = 2.5 * SIGMA;
const GAMMA: f64 = 3.0;

#[derive(AtomData, Default)]
struct LjEnergy {
    #[reverse]
    #[zero]
    pe: Vec<f64>,
}

fn lj_force_and_damp(
    mut atoms: ResMut<Atom>,
    neighbor: Res<Neighbor>,
    registry: Res<AtomDataRegistry>,
) {
    let nlocal = atoms.nlocal() as usize;
    let ntot = atoms.len();
    let cutoff2 = CUTOFF * CUTOFF;
    let sigma2 = SIGMA * SIGMA;

    let mut energy = registry.expect_mut::<LjEnergy>("lj_force_and_damp");
    // Ensure ghost slots are sized before writing pair energy.
    if energy.pe.len() < ntot {
        energy.pe.resize(ntot, 0.0);
    }

    for (i, j) in neighbor.pairs(nlocal) {
        let pi = atoms.pos[i];
        let pj = atoms.pos[j];
        let d = [pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 >= cutoff2 || r2 == 0.0 {
            continue;
        }
        let sr2 = sigma2 / r2;
        let sr6 = sr2 * sr2 * sr2;
        let sr12 = sr6 * sr6;
        let fpair = 24.0 * EPSILON * (2.0 * sr12 - sr6) / r2;
        let f = [fpair * d[0], fpair * d[1], fpair * d[2]];
        atoms.force[i][0] += f[0];
        atoms.force[i][1] += f[1];
        atoms.force[i][2] += f[2];
        atoms.force[j][0] -= f[0];
        atoms.force[j][1] -= f[1];
        atoms.force[j][2] -= f[2];
        let u = 4.0 * EPSILON * (sr12 - sr6);
        energy.pe[i] += 0.5 * u;
        energy.pe[j] += 0.5 * u;
    }

    for i in 0..nlocal {
        let v = atoms.vel[i];
        atoms.force[i][0] -= GAMMA * v[0];
        atoms.force[i][1] -= GAMMA * v[1];
        atoms.force[i][2] -= GAMMA * v[2];
    }
}

fn min_image_separation(atoms: &Atom, domain: &Domain) -> f64 {
    let a = atoms.pos[0];
    let b = atoms.pos[1];
    let mut r2 = 0.0;
    for k in 0..3 {
        let l = domain.boundaries_high[k] - domain.boundaries_low[k];
        let mut dx = a[k] - b[k];
        while dx > 0.5 * l {
            dx -= l;
        }
        while dx < -0.5 * l {
            dx += l;
        }
        r2 += dx * dx;
    }
    r2.sqrt()
}

fn main() {
    let toml = "\
[domain]
x_low = 0.0
x_high = 10.0
y_low = 0.0
y_high = 10.0
z_low = 0.0
z_high = 10.0
boundary_x = \"periodic\"
boundary_y = \"periodic\"
boundary_z = \"periodic\"

[neighbor]
skin_fraction = 1.3
";

    let mut app = App::new();
    app.add_resource(Config::from_str(toml));

    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(CommunicationPlugin);

    register_atom_data!(&mut app, LjEnergy::default());

    app.add_update_system(lj_force_and_damp, ParticleSimScheduleSet::Force);
    app.add_plugins(VelocityVerletPlugin::new());

    app.prepare();

    // Seed straddling the x = 0 / x = 10 periodic face so interaction crosses a ghost image.
    {
        let cell = app
            .get_mut_resource(std::any::TypeId::of::<Atom>())
            .expect("AtomPlugin registers the Atom resource");
        let mut binder = cell.borrow_mut();
        let atoms = binder.downcast_mut::<Atom>().unwrap();
        atoms.dt = 2e-3;
        // SAFETY: Seeding before the first step; LjEnergy is #[zero] and resized to atoms.len() each step.
        unsafe { atoms.push_test_atom(0, [0.5, 5.0, 5.0], CUTOFF, 1.0) };
        // SAFETY: Same as above.
        unsafe { atoms.push_test_atom(1, [9.4, 5.0, 5.0], CUTOFF, 1.0) };
        // SAFETY: Matches the 2 pushed local atoms and 0 ghosts.
        unsafe { atoms.set_layout_unchecked(2, 0, 2) };
    }

    let nsteps = 40_000;
    for _ in 0..nsteps {
        app.run();
    }

    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let domain = app.get_resource_ref::<Domain>().unwrap();
    let registry = app.get_resource_ref::<AtomDataRegistry>().unwrap();

    let r_final = min_image_separation(&atoms, &domain);
    let r_min = 2.0_f64.powf(1.0 / 6.0) * SIGMA;

    let energy = registry.expect::<LjEnergy>("lj_dimer main");
    let nlocal = atoms.nlocal() as usize;
    let total_pe: f64 = energy.pe[..nlocal].iter().sum();
    let expected_pe = -EPSILON;

    let nghost = atoms.nghost();

    println!("SOIL LJ-MD dimer (a non-DEM particle method on the SOIL substrate)");
    println!(
        "  ghosts present at end : {nghost}  (pair is ghost-mediated across the periodic face)"
    );
    println!("  relaxed separation    : r = {r_final:.9} σ");
    println!("  analytic well minimum : r_min = 2^(1/6) σ = {r_min:.9}");
    println!("  |r − r_min|           : {:.3e}", (r_final - r_min).abs());
    println!("  total potential energy: U = {total_pe:.9} ε   (from reverse-comm LjEnergy column)");
    println!("  analytic well depth   : U(r_min) = −ε = {expected_pe:.9}");
    println!(
        "  |U − (−ε)|            : {:.3e}",
        (total_pe - expected_pe).abs()
    );

    assert!(
        nghost > 0,
        "expected ghost atoms — the pair should be ghost-mediated"
    );

    assert!(
        (r_final - r_min).abs() < 1e-6,
        "relaxed separation {r_final} should equal r_min = {r_min} (2^(1/6)·σ)"
    );

    assert!(
        (total_pe - expected_pe).abs() < 1e-6,
        "total potential energy {total_pe} should equal U(r_min) = −ε = {expected_pe}"
    );

    println!("OK — SOIL substrate served a second particle method (Lennard-Jones MD).");
}
