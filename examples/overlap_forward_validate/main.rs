//! MPI validation comparing `forward_comm_overlap` against standard `forward_comm` on an LJ gas.

use std::fs;
use std::io::Write as IoWrite;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    classify_boundary_atoms, forward_comm_overlap, Accum, Atom, AtomDataRegistry, AtomPlugin,
    CommBuffers, CommConfig, CommResource, CommTopology, CommunicationPlugin, Config, Domain,
    DomainPlugin, ForwardCommPrecision, Neighbor, NeighborPlugin, ParticleSimScheduleSet,
    ParticleStore, Real,
};

const EPSILON: f64 = 1.0;
const SIGMA: f64 = 1.0;
const CUTOFF: f64 = 2.5 * SIGMA;
const ATOM_RADIUS: f64 = 1.25 * SIGMA;
const NCELL: usize = 16;
const VEL_SCALE: f64 = 0.35;
const DT: f64 = 1.5e-3;
const NSTEPS: usize = 300;
const SEED: u64 = 0x5011_0432_ABCD_1234;

fn lattice_spacing() -> f64 {
    2.0_f64.powf(1.0 / 6.0) * SIGMA
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn signed_unit(state: &mut u64) -> f64 {
    let u = (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64;
    2.0 * u - 1.0
}

#[derive(Default)]
struct OverlapAudit {
    interior_ran_before_boundary: bool,
    interior_atoms: usize,
    boundary_atoms: usize,
    steps: usize,
}

// Full-list (`newton = false`) pass writing only `force[i]` so splitting by boundary mask
// preserves per-atom accumulation order.
fn lj_force_pass<F: Fn(usize) -> bool>(atoms: &mut Atom, neighbor: &Neighbor, want: F) {
    let nlocal = atoms.nlocal() as usize;
    let cutoff2 = CUTOFF * CUTOFF;
    let sigma2 = SIGMA * SIGMA;
    for (i, j) in neighbor.pairs(nlocal) {
        if !want(i) {
            continue;
        }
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
        atoms.force[i][0] += (fpair * d[0]) as Accum;
        atoms.force[i][1] += (fpair * d[1]) as Accum;
        atoms.force[i][2] += (fpair * d[2]) as Accum;
    }
}

fn force_baseline(mut atoms: ResMut<Atom>, neighbor: Res<Neighbor>) {
    lj_force_pass(&mut atoms, &neighbor, |_| true);
}

fn force_overlap(
    mut atoms: ResMut<Atom>,
    neighbor: Res<Neighbor>,
    registry: Res<AtomDataRegistry>,
    comm: Res<CommResource>,
    topo: Res<CommTopology>,
    mut buffers: ResMut<CommBuffers>,
    mut audit: ResMut<OverlapAudit>,
) {
    let nlocal = atoms.nlocal() as usize;
    let mask = classify_boundary_atoms(&neighbor, nlocal);

    let mut pool = std::mem::take(&mut buffers.forward_scratch);
    let mut interior_ran = false;
    {
        let neighbor_ref = &*neighbor;
        let mask_ref = &mask;
        let mut interior = |a: &mut Atom| {
            lj_force_pass(a, neighbor_ref, |i| !mask_ref[i]);
            interior_ran = true;
        };
        forward_comm_overlap(
            &mut atoms,
            &registry,
            &topo,
            &**comm,
            &mut pool,
            &mut interior,
        );
    }
    buffers.forward_scratch = pool;

    lj_force_pass(&mut atoms, &neighbor, |i| mask[i]);

    audit.interior_ran_before_boundary = interior_ran;
    audit.interior_atoms = mask.iter().filter(|&&b| !b).count();
    audit.boundary_atoms = mask.iter().filter(|&&b| b).count();
    audit.steps += 1;
    assert!(
        interior_ran,
        "overlap invariant violated: the interior force closure did not execute \
         inside forward_comm_overlap before the boundary pass"
    );
}

fn initial_integration(mut atoms: ResMut<Atom>) {
    let dt = atoms.dt as Accum;
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let half_dt_over_m = 0.5 * dt * atoms.inv_mass[i] as Accum;
        for k in 0..3 {
            let v = atoms.vel[i][k] as Accum + half_dt_over_m * atoms.force[i][k];
            atoms.vel[i][k] = v as Real;
            atoms.pos[i][k] = (atoms.pos[i][k] as Accum + v * dt) as Real;
        }
    }
}
fn final_integration(mut atoms: ResMut<Atom>) {
    let dt = atoms.dt as Accum;
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let half_dt_over_m = 0.5 * dt * atoms.inv_mass[i] as Accum;
        for k in 0..3 {
            atoms.vel[i][k] =
                (atoms.vel[i][k] as Accum + half_dt_over_m * atoms.force[i][k]) as Real;
        }
    }
}

fn main() {
    let cfg_path = std::env::args()
        .nth(1)
        .expect("usage: overlap_forward_validate <config.toml>");
    let overlap = std::env::var("SOIL_OVERLAP")
        .map(|s| s == "1")
        .unwrap_or(false);

    let toml = fs::read_to_string(&cfg_path)
        .unwrap_or_else(|e| panic!("cannot read config {cfg_path}: {e}"));
    let mut app = App::new();
    app.add_resource(Config::from_str(&toml));

    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(CommunicationPlugin);

    if overlap {
        app.add_resource(OverlapAudit::default());
        app.add_update_system(force_overlap, ParticleSimScheduleSet::Force);
    } else {
        app.add_update_system(force_baseline, ParticleSimScheduleSet::Force);
    }
    app.add_update_system(
        initial_integration,
        ParticleSimScheduleSet::InitialIntegration,
    );
    app.add_update_system(final_integration, ParticleSimScheduleSet::FinalIntegration);

    app.prepare();

    let (sub_low, sub_high, ranks, rank, forward_precision) = {
        let domain = app.get_resource_ref::<Domain>().unwrap();
        let comm = app.get_resource_ref::<CommResource>().unwrap();
        let comm_config = app.get_resource_ref::<CommConfig>().unwrap();
        (
            domain.sub_domain_low,
            domain.sub_domain_high,
            comm.size(),
            comm.rank(),
            comm_config.forward_precision,
        )
    };
    let a = lattice_spacing();
    {
        let atom_cell = app
            .resource_cell(std::any::TypeId::of::<Atom>())
            .expect("AtomPlugin registers the Atom resource");
        let registry_cell = app
            .resource_cell(std::any::TypeId::of::<AtomDataRegistry>())
            .expect("AtomPlugin registers the AtomDataRegistry resource");
        let mut atom_resource = atom_cell.borrow_mut();
        let registry_resource = registry_cell.borrow();
        let atoms = atom_resource.downcast_mut::<Atom>().unwrap();
        let registry = registry_resource
            .downcast_ref::<AtomDataRegistry>()
            .unwrap();
        atoms.dt = DT;
        let global_natoms = (NCELL * NCELL * NCELL) as u64;
        // Identical PRNG stream across all ranks ensures decomposition-independent initial state.
        let mut rng: u64 = SEED;
        for gx in 0..NCELL {
            for gy in 0..NCELL {
                for gz in 0..NCELL {
                    let tag = (gx * NCELL * NCELL + gy * NCELL + gz) as u32;
                    let pos = [
                        (gx as f64 + 0.5) * a + 0.05 * a * signed_unit(&mut rng),
                        (gy as f64 + 0.5) * a + 0.05 * a * signed_unit(&mut rng),
                        (gz as f64 + 0.5) * a + 0.05 * a * signed_unit(&mut rng),
                    ];
                    let vel = [
                        VEL_SCALE * signed_unit(&mut rng),
                        VEL_SCALE * signed_unit(&mut rng),
                        VEL_SCALE * signed_unit(&mut rng),
                    ];
                    let owned = (0..3).all(|k| pos[k] >= sub_low[k] && pos[k] < sub_high[k]);
                    if owned {
                        ParticleStore::new(atoms, registry)
                            .push_default_local(global_natoms)
                            .expect("seed a locally owned atom");
                        let idx = atoms.len() - 1;
                        atoms.tag[idx] = tag;
                        atoms.pos[idx] = [pos[0] as Real, pos[1] as Real, pos[2] as Real];
                        atoms.vel[idx] = [vel[0] as Real, vel[1] as Real, vel[2] as Real];
                        atoms.cutoff_radius[idx] = ATOM_RADIUS as Real;
                        atoms.mass[idx] = 1.0;
                        atoms.inv_mass[idx] = 1.0;
                    }
                }
            }
        }
    }

    for _ in 0..NSTEPS {
        app.run();
    }

    let dir = "examples/overlap_forward_validate/data";
    fs::create_dir_all(dir).ok();
    let mode = if overlap {
        "overlap"
    } else if forward_precision == ForwardCommPrecision::F32 {
        "f32"
    } else {
        "baseline"
    };
    let path = format!("{dir}/state_{mode}_n{ranks}_rank{rank}.csv");
    {
        let atoms = app.get_resource_ref::<Atom>().unwrap();
        let mut f = fs::File::create(&path).expect("cannot create state csv");
        writeln!(f, "tag,x,y,z,vx,vy,vz").unwrap();
        for i in 0..atoms.nlocal() as usize {
            writeln!(
                f,
                "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                atoms.tag[i],
                atoms.pos[i][0],
                atoms.pos[i][1],
                atoms.pos[i][2],
                atoms.vel[i][0],
                atoms.vel[i][1],
                atoms.vel[i][2],
            )
            .unwrap();
        }
    }

    if rank == 0 {
        println!(
            "MODE={mode} ranks={ranks} nsteps={NSTEPS} natoms={}",
            NCELL * NCELL * NCELL
        );
    }
    if overlap {
        let audit = app.get_resource_ref::<OverlapAudit>().unwrap();
        let comm = app.get_resource_ref::<CommResource>().unwrap();
        let gi = comm.all_reduce_sum_f64(audit.interior_atoms as f64) as usize;
        let gb = comm.all_reduce_sum_f64(audit.boundary_atoms as f64) as usize;
        if rank == 0 {
            println!(
                "AUDIT ranks={ranks} interior_atoms={gi} boundary_atoms={gb} \
                 interior_ran_before_boundary={}",
                audit.interior_ran_before_boundary
            );
        }
    }

    // Must run after the last MPI collective (audit all-reduce) before MPI_Finalize.
    app.run_cleanup();
}
