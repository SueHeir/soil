//! Wrapping, sorting and the neighbor list must be rebuilt in the same step.

use std::collections::BTreeMap;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    Accum, Atom, AtomDataRegistry, AtomPlugin, CommResource, CommunicationPlugin, Config, Domain,
    DomainPlugin, Neighbor, NeighborPlugin, ParticleSimScheduleSet, ParticleStore, Real,
    SingleProcessComm,
};

const BOX: f64 = 9.0;
const RADIUS: f64 = 0.5;
const SPEED: f64 = 0.01;

#[derive(Clone, Copy)]
struct Particle {
    pos: [f64; 3],
    vel: [f64; 3],
}

/// Force and unwrapped position of each atom, by tag.
type State = BTreeMap<u32, ([f64; 3], [f64; 3])>;

fn drift(mut atoms: ResMut<Atom>) {
    let atoms = &mut *atoms;
    let nlocal = atoms.nlocal() as usize;
    for (pos, vel) in atoms.pos.iter_mut().zip(atoms.vel.iter()).take(nlocal) {
        for (x, v) in pos.iter_mut().zip(vel) {
            *x += *v;
        }
    }
}

#[allow(clippy::unnecessary_cast)]
fn unit_repulsion(mut atoms: ResMut<Atom>, neighbor: Res<Neighbor>) {
    for (i, j) in neighbor.pairs(atoms.nlocal() as usize) {
        let d: [f64; 3] = std::array::from_fn(|k| atoms.pos[j][k] as f64 - atoms.pos[i][k] as f64);
        let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
        if r < 2.0 * RADIUS {
            for (k, dk) in d.iter().enumerate() {
                atoms.force[i][k] -= (dk / r) as Accum;
                atoms.force[j][k] += (dk / r) as Accum;
            }
        }
    }
}

#[allow(clippy::unnecessary_cast)]
fn build(particles: &[Particle], boundary_z: &str, sort_every: usize) -> App {
    let mut app = App::new();
    app.add_resource(Config::from_str(&format!(
        r#"
[domain]
x_high = {BOX:?}
y_high = {BOX:?}
z_high = {BOX:?}
boundary_z = "{boundary_z}"

[neighbor]
skin_fraction = 1.5
sort_every = {sort_every}
"#
    )));
    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(CommunicationPlugin);
    app.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    let particles = particles.to_vec();
    app.add_setup_system(
        move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            for (tag, p) in particles.iter().enumerate() {
                ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(particles.len() as u64)
                    .expect("seed atom");
                atoms.tag[tag] = tag as u32;
                atoms.pos[tag] = p.pos.map(|x| x as Real);
                atoms.vel[tag] = p.vel.map(|v| v as Real);
                atoms.cutoff_radius[tag] = RADIUS as Real;
            }
        },
        soil_core::ScheduleSetupSet::Setup,
    );
    app.add_update_system(drift, ParticleSimScheduleSet::InitialIntegration);
    app.add_update_system(unit_repulsion, ParticleSimScheduleSet::Force);
    app.prepare();
    app
}

#[allow(clippy::unnecessary_cast)]
fn state(app: &App) -> State {
    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let domain = app.get_resource_ref::<Domain>().unwrap();
    let n = atoms.nlocal() as usize;
    (0..n)
        .map(|i| {
            let force = std::array::from_fn(|k| atoms.force[i][k] as f64);
            let unwrapped = std::array::from_fn(|k| {
                atoms.pos[i][k] as f64 + f64::from(atoms.image[i][k]) * domain.size[k]
            });
            (atoms.tag[i], (force, unwrapped))
        })
        .collect()
}

fn assert_close(a: [f64; 3], b: [f64; 3], what: &str) {
    for k in 0..3 {
        assert!((a[k] - b[k]).abs() < 1e-4, "{what}: {a:?}, expected {b:?}");
    }
}

/// Two atoms that swap cells, so that a forced sort always has work to do.
fn swapping_bystanders() -> [Particle; 2] {
    [
        Particle {
            pos: [4.45, 2.25, 4.5],
            vel: [SPEED, 0.0, 0.0],
        },
        Particle {
            pos: [4.55, 6.75, 4.5],
            vel: [-SPEED, 0.0, 0.0],
        },
    ]
}

#[test]
#[cfg_attr(miri, ignore = "slow, and has no unsafe code of its own")]
fn forced_sort_counts_a_pair_once_across_every_face_edge_and_corner() {
    for code in 0..27 {
        let dir = [code % 3, code / 3 % 3, code / 9].map(|c| f64::from(c - 1));
        let norm = dir.iter().map(|d| d * d).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        // The leader leaves the box at step 4; its partner is already across the boundary.
        let leader: [f64; 3] = dir.map(|d| {
            if d == 0.0 {
                1.0
            } else {
                BOX / 2.0 + d * (BOX / 2.0 - 0.035)
            }
        });
        let normal = dir.map(|d| d / norm);
        let vel = dir.map(|d| d * SPEED);
        let partner = std::array::from_fn(|k| (leader[k] + 0.8 * normal[k]).rem_euclid(BOX));
        let [p, q] = swapping_bystanders();
        let particles = [
            Particle { pos: leader, vel },
            Particle { pos: partner, vel },
            p,
            q,
        ];
        for sort_every in [0, 10] {
            let mut app = build(&particles, "periodic", sort_every);
            for step in 1..=14 {
                app.run();
                let state = state(&app);
                let what = format!("direction {dir:?}, sort_every {sort_every}, step {step}");
                assert_close(state[&0].0, normal.map(|n| -n), &what);
                assert_close(state[&1].0, normal, &what);
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "slow, and has no unsafe code of its own")]
fn shrink_wrap_keeps_wrapping_the_periodic_axes() {
    let vel = [0.2, 0.0, SPEED];
    let start = [[4.0, 1.0, 4.0], [4.8, 1.0, 4.0]];
    let particles = start.map(|pos| Particle { pos, vel });
    let mut app = build(&particles, "shrink-wrap", 0);
    for step in 1..=150 {
        app.run();
        let atoms = app.get_resource_ref::<Atom>().unwrap();
        let state = state(&app);
        for (tag, start) in (0u32..).zip(start) {
            let what = format!("atom {tag}, step {step}");
            let sign = if tag == 0 { -1.0 } else { 1.0 };
            let expected = std::array::from_fn(|k| start[k] + f64::from(step) * vel[k]);
            assert_close(state[&tag].0, [sign, 0.0, 0.0], &what);
            assert_close(state[&tag].1, expected, &what);
        }
        for x in atoms.pos.iter().take(2).map(|p| p[0]) {
            assert!((0.0..BOX as Real).contains(&x), "step {step}: x = {x}");
        }
    }
}

/// Moves every local atom along z, away from the middle of the box.
fn spread(mut atoms: ResMut<Atom>) {
    let nlocal = atoms.nlocal() as usize;
    for pos in atoms.pos.iter_mut().take(nlocal) {
        pos[2] += if pos[2] < (BOX / 2.0) as Real {
            -0.01
        } else {
            0.01
        };
    }
}

#[test]
#[cfg_attr(miri, ignore = "slow, and has no unsafe code of its own")]
fn shrink_wrap_covers_atoms_moved_late_in_the_step() {
    let vel = [0.0; 3];
    let particles = [3.0, 6.0].map(|z| Particle {
        pos: [4.5, 4.5, z],
        vel,
    });
    let mut app = build(&particles, "shrink-wrap", 0);
    app.add_update_system(
        |mut domain: ResMut<Domain>| domain.shrink_wrap_padding = 0.005,
        ParticleSimScheduleSet::PreInitialIntegration,
    );
    app.add_update_system(spread, ParticleSimScheduleSet::PostInitialIntegration);
    app.prepare();
    for step in 1..=20 {
        app.run();
        assert_eq!(state(&app).len(), 2, "atoms left after step {step}");
    }
}
