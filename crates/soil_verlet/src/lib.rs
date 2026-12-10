//! Translational Velocity Verlet time integration (kick-drift-kick).
//!
//! [`initial_integration`] runs at [`ParticleSimScheduleSet::InitialIntegration`]
//! (half-kick with previous-step forces, then position drift); [`final_integration`]
//! runs at [`ParticleSimScheduleSet::FinalIntegration`] (completing half-kick).
//! Integrates local atoms (`0..nlocal`) only; particles with `inv_mass == 0` stay fixed.

#![warn(missing_docs)]

use grass_app::prelude::*;
use grass_scheduler::prelude::*;

use soil_core::{Accum, Atom, ParticleSimScheduleSet, Real};

/// Registers translational Velocity Verlet integration systems.
pub struct VelocityVerletPlugin {
    /// Optional `[[run]]` stage name restricting when integration runs (`None` = all stages).
    pub stage: Option<String>,
}

impl VelocityVerletPlugin {
    /// Creates a Verlet plugin that runs in all stages.
    pub fn new() -> Self {
        Self { stage: None }
    }

    /// Creates a Verlet plugin restricted to the named `[[run]]` stage.
    pub fn for_stage(name: &str) -> Self {
        Self {
            stage: Some(name.to_string()),
        }
    }
}

impl Default for VelocityVerletPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for VelocityVerletPlugin {
    fn build(&self, app: &mut App) {
        if let Some(ref stage_name) = self.stage {
            app.add_update_system(
                initial_integration.run_if(in_stage(stage_name)),
                ParticleSimScheduleSet::InitialIntegration,
            )
            .add_update_system(
                final_integration.run_if(in_stage(stage_name)),
                ParticleSimScheduleSet::FinalIntegration,
            );
        } else {
            app.add_update_system(
                initial_integration,
                ParticleSimScheduleSet::InitialIntegration,
            )
            .add_update_system(final_integration, ParticleSimScheduleSet::FinalIntegration);
        }
    }
}

/// First Verlet half-step: half-kick velocity using previous-step forces, then drift position.
pub fn initial_integration(mut atoms: ResMut<Atom>) {
    let dt_a = atoms.dt as Accum;
    let nlocal = atoms.nlocal() as usize;
    let atoms = &mut *atoms;
    let inv_mass = &atoms.inv_mass[..nlocal];
    let force = &atoms.force[..nlocal];
    let vel = atoms.vel.iter_mut().take(nlocal);
    let pos = atoms.pos.iter_mut().take(nlocal);

    for (((&inv_m, f), v), p) in inv_mass.iter().zip(force).zip(vel).zip(pos) {
        let half_dt_over_m: Accum = 0.5 * dt_a * inv_m as Accum;
        let v0 = v[0] as Accum + half_dt_over_m * f[0];
        let v1 = v[1] as Accum + half_dt_over_m * f[1];
        let v2 = v[2] as Accum + half_dt_over_m * f[2];
        v[0] = v0 as Real;
        v[1] = v1 as Real;
        v[2] = v2 as Real;
        p[0] = (p[0] as Accum + v0 * dt_a) as Real;
        p[1] = (p[1] as Accum + v1 * dt_a) as Real;
        p[2] = (p[2] as Accum + v2 * dt_a) as Real;
    }
}

/// Second Verlet half-step: completing velocity kick using current-step forces.
pub fn final_integration(mut atoms: ResMut<Atom>) {
    let dt_a = atoms.dt as Accum;
    let nlocal = atoms.nlocal() as usize;
    let atoms = &mut *atoms;
    let inv_mass = &atoms.inv_mass[..nlocal];
    let force = &atoms.force[..nlocal];
    let vel = atoms.vel.iter_mut().take(nlocal);

    for ((&inv_m, f), v) in inv_mass.iter().zip(force).zip(vel) {
        let half_dt_over_m: Accum = 0.5 * dt_a * inv_m as Accum;
        v[0] = (v[0] as Accum + half_dt_over_m * f[0]) as Real;
        v[1] = (v[1] as Accum + half_dt_over_m * f[1]) as Real;
        v[2] = (v[2] as Accum + half_dt_over_m * f[2]) as Real;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use soil_core::Atom;

    #[cfg(feature = "precision-double")]
    const ATOM_TOL: f64 = 1e-10;
    #[cfg(not(feature = "precision-double"))]
    const ATOM_TOL: f64 = 1e-4;

    #[inline]
    fn real_to_f64(x: Real) -> f64 {
        #[cfg(feature = "precision-double")]
        {
            x
        }
        #[cfg(not(feature = "precision-double"))]
        {
            f64::from(x)
        }
    }

    fn make_single_atom(dt: f64, vel: [Real; 3], force: [Accum; 3]) -> Atom {
        let mut atom = Atom::new();
        atom.dt = dt;
        // SAFETY: Core-only test fixture with no registered AtomData extensions;
        // layout is set immediately below to match the single pushed row.
        unsafe { atom.push_test_atom(0, [0.0; 3], 0.001, 1.0) };
        atom.vel[0] = vel;
        atom.force[0] = force;
        // SAFETY: Core-only fixture with 1 local row, 0 ghost rows, and no extensions.
        unsafe { atom.set_layout_unchecked(1, 0, 1) };
        atom
    }

    fn make_atom() -> Atom {
        make_single_atom(0.01, [1.0, 0.0, 0.0], [2.0, 0.0, 0.0])
    }

    #[test]
    fn initial_integration_updates_position_and_velocity() {
        let mut app = App::new();
        app.add_resource(make_atom());
        app.add_update_system(
            initial_integration,
            ParticleSimScheduleSet::InitialIntegration,
        );
        app.organize_systems();
        app.run();

        let atom = app.get_resource_ref::<Atom>().unwrap();
        assert!((real_to_f64(atom.vel[0][0]) - 1.01).abs() < ATOM_TOL);
        assert!((real_to_f64(atom.pos[0][0]) - 0.0101).abs() < ATOM_TOL);
    }

    #[test]
    fn velocity_verlet_second_order_convergence() {
        let k = 1.0;
        let x0 = 1.0;
        let v0 = 0.0;
        let t_final = 1.0;

        let run_harmonic = |dt: f64| -> (f64, f64) {
            let nsteps = (t_final / dt).round() as usize;
            let mut x = x0;
            let mut v = v0;
            for _ in 0..nsteps {
                let f = -k * x;
                v += 0.5 * dt * f;
                x += v * dt;
                let f_new = -k * x;
                v += 0.5 * dt * f_new;
            }
            (x, v)
        };

        let exact_x = t_final.cos();
        let (x1, _) = run_harmonic(0.01);
        let (x2, _) = run_harmonic(0.005);
        let (x3, _) = run_harmonic(0.0025);

        let err1 = (x1 - exact_x).abs();
        let err2 = (x2 - exact_x).abs();
        let err3 = (x3 - exact_x).abs();

        let ratio_12 = err1 / err2;
        let ratio_23 = err2 / err3;

        assert!(
            (ratio_12 - 4.0).abs() < 0.5,
            "VV convergence dt→dt/2: error ratio should be ~4, got {:.2} (errs: {:.2e}, {:.2e})",
            ratio_12,
            err1,
            err2
        );
        assert!(
            (ratio_23 - 4.0).abs() < 0.5,
            "VV convergence dt/2→dt/4: error ratio should be ~4, got {:.2} (errs: {:.2e}, {:.2e})",
            ratio_23,
            err2,
            err3
        );
    }

    #[test]
    fn velocity_verlet_energy_conservation_harmonic() {
        let k: f64 = 100.0;
        let x0: f64 = 0.1;
        let v0: f64 = 0.0;
        let dt: f64 = 1e-4;
        let nsteps = 10000;

        let mut x = x0;
        let mut v = v0;
        let e_initial: f64 = 0.5 * k * x * x + 0.5 * v * v;

        for _ in 0..nsteps {
            let f = -k * x;
            v += 0.5 * dt * f;
            x += v * dt;
            let f_new = -k * x;
            v += 0.5 * dt * f_new;
        }

        let e_final = 0.5 * k * x * x + 0.5 * v * v;
        let rel_drift = (e_final - e_initial).abs() / e_initial.abs();

        assert!(
            rel_drift < 1e-6,
            "VV energy drift over {} steps: relative = {:.2e} (should be < 1e-6)",
            nsteps,
            rel_drift
        );
    }

    #[test]
    fn free_particle_constant_velocity() {
        let mut app = App::new();
        app.add_resource(make_single_atom(0.001, [1.5, -2.3, 0.7], [0.0; 3]));
        app.add_update_system(
            initial_integration,
            ParticleSimScheduleSet::InitialIntegration,
        );
        app.add_update_system(final_integration, ParticleSimScheduleSet::FinalIntegration);
        app.organize_systems();

        for _ in 0..1000 {
            app.run();
        }

        let atom = app.get_resource_ref::<Atom>().unwrap();
        let t = 1.0;
        assert!(
            (real_to_f64(atom.pos[0][0]) - 1.5 * t).abs() < ATOM_TOL,
            "x position: {}",
            atom.pos[0][0]
        );
        assert!(
            (real_to_f64(atom.pos[0][1]) - (-2.3 * t)).abs() < ATOM_TOL,
            "y position: {}",
            atom.pos[0][1]
        );
        assert!(
            (real_to_f64(atom.vel[0][0]) - 1.5).abs() < ATOM_TOL,
            "x velocity preserved: {}",
            atom.vel[0][0]
        );
    }

    #[test]
    fn constant_force_parabolic_trajectory() {
        let dt: f64 = 0.0001;
        let nsteps = 10000;
        let mass: f64 = 2.0;
        let g: f64 = -9.81;
        let a = g;

        let mut x: f64 = 10.0;
        let mut v: f64 = 5.0;
        let f = mass * g;

        for _ in 0..nsteps {
            v += 0.5 * dt * f / mass;
            x += v * dt;
            v += 0.5 * dt * f / mass;
        }

        let t = nsteps as f64 * dt;
        let expected_x = 10.0 + 5.0 * t + 0.5 * a * t * t;
        let expected_v = 5.0 + a * t;

        assert!(
            (x - expected_x).abs() < 1e-10,
            "z pos: got {}, expected {}",
            x,
            expected_x
        );
        assert!(
            (v - expected_v).abs() < 1e-10,
            "vz: got {}, expected {}",
            v,
            expected_v
        );
    }

    #[test]
    fn final_integration_updates_velocity_only() {
        let mut app = App::new();
        app.add_resource(make_atom());
        app.add_update_system(final_integration, ParticleSimScheduleSet::FinalIntegration);
        app.organize_systems();
        app.run();

        let atom = app.get_resource_ref::<Atom>().unwrap();
        assert!((real_to_f64(atom.vel[0][0]) - 1.01).abs() < ATOM_TOL);
        assert!((real_to_f64(atom.pos[0][0]) - 0.0).abs() < ATOM_TOL);
    }
}
