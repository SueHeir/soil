//! Random clouds of particles under balancer, `pbc`, `exchange` and `borders` on real ranks: no
//! particle is lost, each is on the rank that owns it, and all its ghosts are there.

#![cfg(feature = "mpi_backend")]
#![allow(clippy::unnecessary_cast, clippy::useless_conversion)]

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::*;
use std::{
    any::TypeId,
    ops::Range,
    process::Command,
    sync::{Mutex, PoisonError},
};

/// Set for a rank: the seeds to run, as `first..end`.
const CHILD: &str = "SOIL_LOAD_BALANCE_SEEDS";
/// Most of them stop, on some number of ranks, if the balancer leaves no margin for rounding; seed
/// 121 does in `f32` if the margin does not depend on the precision.
const SEEDS: &[Range<u64>] = &[33..40, 51..52, 120..123, 167..168, 201..202];
const ATOMS: usize = 240;
const STEPS: usize = 40;

/// Uniform numbers in `[0, 1)`.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as f64 / (1_u64 << 31) as f64
    }

    fn vector(&mut self) -> [f64; 3] {
        [self.next(), self.next(), self.next()]
    }
}

/// One setup, the same on all ranks.
struct Case {
    domain: Domain,
    /// Start positions as fractions of the box.
    starts: Vec<[f64; 3]>,
    drift: f64,
    wind: f64,
    every: usize,
    nbins: usize,
}

fn case(seed: u64, comm: &MpiCommBackend) -> Case {
    let mut random = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_1234);
    let periodic = random.next() < 0.7;
    let scale = [1.0, 1e-3, 1e3][(random.next() * 3.0) as usize];
    // Some boxes are far from the origin, where rounding is coarse compared with the box.
    let far = [0.0, 4.0, 100.0][(random.next() * 3.0) as usize];
    let low = random.vector().map(|x| (x - 0.5) * far * scale);
    let size = random.vector().map(|x| (0.5 + x) * scale);
    let config = DomainConfig {
        x_low: low[0],
        x_high: low[0] + size[0],
        y_low: low[1],
        y_high: low[1] + size[1],
        z_low: low[2],
        z_high: low[2] + size[2],
        boundary_x: if periodic {
            BoundaryType::Periodic
        } else {
            BoundaryType::Fixed
        },
        ..Default::default()
    };
    let mut domain = decompose_domain(&config, comm);
    domain.triclinic = random.next() < 0.7;
    let tilt = random.vector().map(|x| x - 0.5);
    if domain.triclinic {
        domain.tilt = [tilt[0] * size[0], tilt[1] * size[0], tilt[2] * size[1]];
    }
    let least = size.into_iter().fold(f64::INFINITY, f64::min);
    domain.ghost_cutoff = (0.03 + 0.2 * random.next()) * least;
    let centers = [random.next(), random.next()];
    let widths = [
        0.01 + 0.4 * random.next() * random.next(),
        0.01 + 0.2 * random.next(),
    ];
    let starts = (0..ATOMS).map(|_| {
        let cloud = usize::from(random.next() < 0.5);
        let x = centers[cloud] + widths[cloud] * (random.next() - 0.5);
        let x = if periodic {
            x.rem_euclid(1.0)
        } else {
            x.clamp(0.01, 0.99)
        };
        [x, random.next(), random.next()]
    });
    let starts = starts.collect();
    Case {
        starts,
        drift: 0.24 * domain.ghost_cutoff * random.next(),
        domain,
        wind: 2.0 * random.next() - 1.0,
        every: 1 + (random.next() * 3.0) as usize,
        nbins: [8, 48, 64, 128][(random.next() * 4.0) as usize],
    }
}

fn run(seed: u64) {
    let mut comm = MpiCommBackend::new(get_mpi_world());
    let (rank, size) = (comm.rank(), comm.size());
    comm.set_processor_grid([size, 1, 1], [rank, 0, 0]);
    if rank == 0 {
        eprintln!("seed {seed}");
    }
    let Case {
        domain,
        starts,
        drift,
        wind,
        every,
        nbins,
    } = case(seed, &comm);
    let (fixed, cutoff) = (!domain.is_periodic(0), domain.ghost_cutoff);
    let registry = AtomDataRegistry::new();
    let mut atoms = Atom::new();
    for (tag, start) in starts.into_iter().enumerate() {
        // By the fraction, so that rounding at a face loses none; `pbc` wraps it.
        if (start[0] * f64::from(size)) as i32 != rank {
            continue;
        }
        let i = atoms.len();
        ParticleStore::new(&mut atoms, &registry)
            .push_default_local(ATOMS as u64)
            .unwrap();
        atoms.tag[i] = tag as u32;
        atoms.pos[i] = place(&domain, start).map(|x| x as Real);
        atoms.cutoff_radius[i] = (0.4 * cutoff) as Real;
    }
    let mut app = App::new();
    app.add_resource(atoms);
    app.add_resource(domain);
    app.add_resource(registry);
    app.add_resource(CommResource(Box::new(comm)));
    app.add_resource(CommBuffers::default());
    app.add_resource(CurrentState(CommState::FullRebuild));
    app.add_resource(CommTopology {
        swap_directions: [[-1; 3]; 2],
        periodic_swap: [[0.0; 3]; 2],
        swap_data: Vec::new(),
        maxneed: [0; 3],
    });
    app.add_update_system(comm_setup, ParticleSimScheduleSet::Setup);
    app.add_update_system(remove_ghost_atoms, ParticleSimScheduleSet::PreExchange);
    app.add_update_system(
        pbc.after(remove_ghost_atoms),
        ParticleSimScheduleSet::PreExchange,
    );
    app.add_update_system(exchange, ParticleSimScheduleSet::Exchange);
    app.add_update_system(borders, ParticleSimScheduleSet::PreNeighbor);
    app.prepare();
    let mut random = Random((seed + 1).wrapping_mul(77 + rank as u64));
    let mut before = ATOMS as f64;
    for step in 0..STEPS {
        if step > 0 {
            edit::<Atom>(&app, |atoms| {
                for i in 0..atoms.nlocal() as usize {
                    let [x, y, z] = random.vector().map(|x| x - 0.5);
                    let shift = [0.7 * wind + 0.6 * x, y, z].map(|x| (drift * x) as Real);
                    for (pos, shift) in atoms.pos[i].iter_mut().zip(shift) {
                        *pos += shift;
                    }
                }
            });
            edit::<CommTopology>(&app, |topology| topology.maxneed = [0; 3]);
        }
        if step > 0 && step % every == 0 {
            let atoms = app.get_resource_ref::<Atom>().unwrap();
            let comm = app.get_resource_ref::<CommResource>().unwrap();
            edit::<Domain>(&app, |domain| rebalance_x(&atoms, domain, &**comm, nbins));
        }
        app.run();

        let atoms = app.get_resource_ref::<Atom>().unwrap();
        let domain = app.get_resource_ref::<Domain>().unwrap();
        let comm = app.get_resource_ref::<CommResource>().unwrap();
        let local = atoms.nlocal() as usize;
        for pos in &atoms.pos[..local] {
            assert!(
                domain.owns(pos.map(f64::from)),
                "seed {seed}, step {step}: {pos:?}"
            );
        }
        let total = comm.all_reduce_sum_f64(local as f64);
        let kept = if fixed {
            total <= before
        } else {
            total == before
        };
        assert!(kept, "seed {seed}, step {step}: {total} of {before} left");
        before = total;
        if step % 20 == 19 {
            check_ghosts(&atoms, &domain, &comm, seed);
        }
    }
}

fn edit<T: 'static>(app: &App, change: impl FnOnce(&mut T)) {
    let cell = app.resource_cell(TypeId::of::<T>()).unwrap();
    change(cell.borrow_mut().downcast_mut().unwrap());
}

fn place(domain: &Domain, fraction: [f64; 3]) -> [f64; 3] {
    if domain.triclinic {
        domain.lamda2x(fraction)
    } else {
        std::array::from_fn(|d| domain.boundaries_low[d] + fraction[d] * domain.size[d])
    }
}

/// Every local particle sees as many particles within the cutoff as all images together give.
fn check_ghosts(atoms: &Atom, domain: &Domain, comm: &CommResource, seed: u64) {
    let local = atoms.nlocal() as usize;
    let mut all = vec![[0.0; 4]; ATOMS];
    for i in 0..local {
        let [x, y, z] = atoms.pos[i].map(f64::from);
        all[atoms.tag[i] as usize] = [x, y, z, 1.0];
    }
    for value in all.iter_mut().flatten() {
        *value = comm.all_reduce_sum_f64(*value);
    }
    // Rounding may move a pair across the cutoff, so no pair may be counted close to it.
    let (inner, outer) = (0.97 * domain.ghost_cutoff, 0.98 * domain.ghost_cutoff);
    let distance = |a: [f64; 3], b: [f64; 3]| {
        let squares = (0..3).map(|d| (a[d] - b[d]).powi(2));
        squares.sum::<f64>().sqrt()
    };
    let reach = |d: usize| i32::from(domain.is_periodic(d));
    let origin = place(domain, [0.0; 3]);
    let mut shifts = Vec::new();
    for x in -reach(0)..=reach(0) {
        for y in -reach(1)..=reach(1) {
            for z in -reach(2)..=reach(2) {
                let corner = place(domain, [x, y, z].map(f64::from));
                shifts.push([0, 1, 2].map(|d| corner[d] - origin[d]));
            }
        }
    }
    let present = all.iter().filter(|other| other[3] > 0.0);
    let images: Vec<[f64; 3]> = present
        .flat_map(|other| {
            shifts
                .iter()
                .map(move |shift| [0, 1, 2].map(|d| other[d] + shift[d]))
        })
        .collect();
    for i in 0..local {
        let pos = atoms.pos[i].map(f64::from);
        let near = |limit: f64| {
            let inside = |other: &&[Real; 3]| distance(other.map(f64::from), pos) < limit;
            atoms.pos.iter().filter(inside).count()
        };
        let (mut least, mut most) = (0, 0);
        for &image in &images {
            let apart = distance(image, pos);
            least += usize::from(apart < inner);
            most += usize::from(apart < outer);
        }
        assert!(
            near(outer) >= least && near(inner) <= most,
            "seed {seed}: {} ghosts and locals near particle {}, expected {least} to {most}",
            near(outer),
            atoms.tag[i]
        );
    }
}

fn on_ranks(name: &str, ranks: usize, seeds: &[Range<u64>]) {
    if let Ok(seeds) = std::env::var(CHILD) {
        for range in seeds.split(',') {
            let (first, end) = range.split_once("..").unwrap();
            for seed in first.parse().unwrap()..end.parse().unwrap() {
                run(seed);
            }
        }
        finalize_mpi();
        return;
    }
    static ONE_JOB: Mutex<()> = Mutex::new(());
    let _one_job = ONE_JOB.lock().unwrap_or_else(PoisonError::into_inner);
    let seeds: Vec<_> = seeds.iter().map(|range| format!("{range:?}")).collect();
    let output = Command::new("mpirun")
        .args(["--timeout", "300", "--oversubscribe", "-np"])
        .arg(ranks.to_string())
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture", "--quiet"])
        .env(CHILD, seeds.join(","))
        .output()
        .expect("mpirun is required");
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{ranks} ranks: {errors}");
}

#[test]
fn three_ranks() {
    on_ranks("three_ranks", 3, SEEDS);
}

#[test]
fn four_ranks() {
    on_ranks("four_ranks", 4, SEEDS);
}

#[test]
fn five_ranks() {
    on_ranks("five_ranks", 5, SEEDS);
}
