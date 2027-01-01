//! Every particle at a face of the box or of a subdomain must have one owner after `pbc` and
//! `exchange`, in every precision, on 1, 2, 3 and 4 ranks.

#![cfg(feature = "mpi_backend")]
#![allow(clippy::unnecessary_cast, clippy::useless_conversion)]

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::*;
use std::{
    io::Write,
    os::unix::process::ExitStatusExt,
    process::{Command, ExitStatus},
    sync::{Mutex, PoisonError},
};

const CHILD: &str = "SOIL_RANK_EDGES_CHILD";

/// Neighbor of `x` in `Real`, `steps` away.
fn step(x: f64, steps: i32) -> Real {
    let mut x = x as Real;
    for _ in 0..steps.abs() {
        x = if steps > 0 {
            x.next_up()
        } else {
            x.next_down()
        };
    }
    x
}

/// Wraps and migrates particles that start on the ranks next to the box ends, and returns the
/// sorted tags and x of this rank with the total number of particles left.
fn migrate(domain: Domain, probes: &[(i32, [Real; 3])]) -> (Vec<(u32, Real)>, usize) {
    let mut comm = MpiCommBackend::new(get_mpi_world());
    let (rank, size) = (comm.rank(), comm.size());
    comm.set_processor_grid([size, 1, 1], [rank, 0, 0]);
    let mut atoms = Atom::new();
    let registry = AtomDataRegistry::new();
    for (tag, &(source, pos)) in probes.iter().enumerate() {
        if rank == source.rem_euclid(size) {
            let i = atoms.len();
            ParticleStore::new(&mut atoms, &registry)
                .push_default_local(probes.len() as u64)
                .unwrap();
            atoms.tag[i] = tag as u32;
            atoms.pos[i] = pos;
        }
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
    app.add_update_system(pbc, ParticleSimScheduleSet::PreExchange);
    app.add_update_system(exchange, ParticleSimScheduleSet::Exchange);
    app.prepare();
    app.run();

    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let domain = app.get_resource_ref::<Domain>().unwrap();
    let local = atoms.nlocal() as usize;
    for i in 0..local {
        let pos = atoms.pos[i].map(f64::from);
        let (x, low, high) = if domain.triclinic {
            let lamda = domain.x2lamda(pos);
            (lamda, domain.sub_lamda_low, domain.sub_lamda_high)
        } else {
            (pos, domain.sub_domain_low, domain.sub_domain_high)
        };
        for d in 0..3 {
            let owned = low[d] <= x[d] && x[d] < high[d];
            assert!(
                owned,
                "axis {d}: {:?} not in [{}, {})",
                x[d], low[d], high[d]
            );
        }
    }
    let mut own: Vec<_> = (0..local)
        .map(|i| (atoms.tag[i], atoms.pos[i][0]))
        .collect();
    own.sort_by_key(|&(tag, _)| tag);
    let comm = app.get_resource_ref::<CommResource>().unwrap();
    (own, comm.all_reduce_sum_f64(local as f64) as usize)
}

/// Periodic box `[low, high)` in x and the unit box in y and z.
fn domain(low: f64, high: f64) -> Domain {
    let mut comm = MpiCommBackend::new(get_mpi_world());
    let (rank, size) = (comm.rank(), comm.size());
    comm.set_processor_grid([size, 1, 1], [rank, 0, 0]);
    let config = DomainConfig {
        x_low: low,
        x_high: high,
        ..Default::default()
    };
    decompose_domain(&config, &comm)
}

/// Particles a few steps from both ends of the box, on the ranks at these ends.
fn check_box_faces() {
    for (low, high) in [(0.0, 1.0), (0.7, 1.9), (-0.3, 0.6), (0.1, 0.9)] {
        let probes: Vec<_> = (-4..=4)
            .flat_map(|steps| [(0, step(low, steps)), (-1, step(high, steps))])
            .chain([(0, (low - 1e-9) as Real), (-1, (high + 1e-9) as Real)])
            .map(|(source, x)| (source, [x, 0.5, 0.5]))
            .collect();
        let (_, total) = migrate(domain(low, high), &probes);
        assert_eq!(total, probes.len(), "box {low} to {high}");
    }
}

/// The same at the faces of a tilted box, where a position has to be mapped back and forth.
fn check_tilted_faces() {
    for (low, high) in [(0.0, 1.0), (0.7, 1.9), (-0.3, 0.6)] {
        let mut domain = domain(low, high);
        domain.triclinic = true;
        domain.tilt = [0.31, 0.17, -0.23];
        let mut probes = Vec::new();
        for k in 0..200 {
            let along = (f64::from(k) + 0.5) / 200.0;
            for steps in -2..=2 {
                // Faces in x, then in y at positions of the first and the last rank.
                let near = |x: [f64; 3], d: usize| {
                    let mut pos = x.map(|x| x as Real);
                    pos[d] = step(x[d], steps);
                    pos
                };
                probes.push((0, near(domain.lamda2x([0.0, along, 1.0 - along]), 0)));
                probes.push((-1, near(domain.lamda2x([1.0, along, 1.0 - along]), 0)));
                probes.push((0, near(domain.lamda2x([0.01, 0.0, along]), 1)));
                probes.push((-1, near(domain.lamda2x([0.99, 1.0, along]), 1)));
            }
        }
        let (_, total) = migrate(domain, &probes);
        assert_eq!(total, probes.len(), "tilted box {low} to {high}");
    }
}

/// Ordinary crossings of the borders of a first subdomain that is about as wide as half the box, or
/// wider, in a straight and in a tilted box.
fn check_wide_subdomain() {
    for width in [0.4, 0.49, 0.499999, 0.5, 0.500001, 0.51, 0.7] {
        for tilt in [[0.0; 3], [0.3, 0.1, -0.2]] {
            for distance in [1e-5, 1e-4, 0.02] {
                check_width(width, tilt, distance);
            }
        }
    }
}

/// Particles that go `distance` beyond the borders of the ranks at both ends of the box.
fn check_width(width: f64, tilt: [f64; 3], distance: f64) {
    let mut domain = domain(0.0, 1.0);
    let comm = MpiCommBackend::new(get_mpi_world());
    let (rank, size) = (comm.rank(), comm.size());
    let plane = |r: i32| match r {
        0 => 0.0,
        r if r == size => 1.0,
        r => width + (1.0 - width) * f64::from(r - 1) / f64::from(size - 1),
    };
    domain.sub_domain_low[0] = plane(rank);
    domain.sub_domain_high[0] = plane(rank + 1);
    domain.sub_lamda_low[0] = plane(rank);
    domain.sub_lamda_high[0] = plane(rank + 1);
    domain.triclinic = tilt != [0.0; 3];
    domain.tilt = tilt;
    let at = |x: f64| {
        let lamda = [x, 0.5, 0.5];
        let pos = if tilt == [0.0; 3] {
            lamda
        } else {
            domain.lamda2x(lamda)
        };
        pos.map(|x| x as Real)
    };
    let probes = [
        (0, at(plane(1) + distance)),
        (0, at(-distance)),
        (1, at(plane(1) - distance)),
        (-1, at(1.0 + distance)),
    ];
    let (own, total) = migrate(domain, &probes);
    let owners = [1 % size, size - 1, 0, 0];
    let tags: Vec<_> = own.iter().map(|&(tag, _)| tag).collect();
    let expected: Vec<_> = (0..4).filter(|&tag| owners[tag as usize] == rank).collect();
    assert_eq!(
        (tags, total),
        (expected, 4),
        "rank {rank}, width {width}, tilt {tilt:?}, distance {distance}"
    );
}

/// A particle at exactly `high`, in boxes whose low + size is another number.
fn check_typed_box() {
    for (low, high) in [HIGHER, LOWER] {
        assert_ne!(low + (high - low), high);
        let probes = [(-1, high.next_down()), (-1, high), (-1, high.next_up())];
        let probes = probes.map(|(source, x)| (source, [x as Real, 0.5, 0.5]));
        let (own, total) = migrate(domain(low, high), &probes);
        assert_eq!(total, 3, "box {low} to {high}");
        for (tag, x) in own {
            let start = probes[tag as usize].1[0];
            let inside = f64::from(start) < high;
            let expected = if inside { f64::from(start) } else { low };
            assert!(
                (f64::from(x) - expected).abs() < 1e-6,
                "particle {tag} at {x}"
            );
        }
    }
}

/// Boxes whose low + size is one step above, and one step below, their upper end.
const HIGHER: (f64, f64) = (0.3, 0.82);
const LOWER: (f64, f64) = (0.1, 0.41);

/// Held during a launch: two jobs whose `mpirun` process ids give the same job number share the
/// shared-memory files of Open MPI and crash each other.
static ONE_JOB: Mutex<()> = Mutex::new(());

/// Runs `check` under `mpirun` on each number of ranks.
fn on_ranks(name: &str, sizes: &[i32], check: fn()) {
    if std::env::var_os(CHILD).is_some() {
        check();
        finalize_mpi();
        return;
    }
    for &size in sizes {
        let _one_job = ONE_JOB.lock().unwrap_or_else(PoisonError::into_inner);
        let Err((message, by_signal)) = launch(name, size) else {
            continue;
        };
        assert!(by_signal, "{message}");
        // Not `eprintln!`, whose output the harness hides if the test passes.
        let notice = format!("{message}\nrepeated once\n");
        std::io::stderr().write_all(notice.as_bytes()).unwrap();
        if let Err((second, _)) = launch(name, size) {
            panic!("{second}\nafter a first launch that failed too: {message}");
        }
    }
}

/// One launch. An error holds its message and whether a signal ended a rank without any panic.
fn launch(name: &str, size: i32) -> Result<(), (String, bool)> {
    let output = Command::new("mpirun")
        .args(["--timeout", "60", "--oversubscribe", "-np"])
        .arg(size.to_string())
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture", "--quiet"])
        .env(CHILD, "1")
        .output()
        .expect("mpirun is required");
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    // `mpirun` ends with 128 + the signal that ended a rank.
    let signal = output.status.code().map_or(0, |code| code - 128);
    let by_signal = (1..=64).contains(&signal);
    let cause = if by_signal {
        format!("a rank ended by {}", ExitStatus::from_raw(signal))
    } else {
        format!("mpirun ended with {}", output.status)
    };
    let message = format!("{name} on {size} ranks: {cause}\n{stderr}");
    Err((message, by_signal && !stderr.contains("panicked at")))
}

#[test]
fn box_faces() {
    on_ranks("box_faces", &[1, 2, 4], check_box_faces);
}

#[test]
fn tilted_faces() {
    on_ranks("tilted_faces", &[1, 2, 4], check_tilted_faces);
}

#[test]
fn wide_subdomain() {
    on_ranks("wide_subdomain", &[1, 2, 3, 4], check_wide_subdomain);
}

#[test]
fn typed_box() {
    on_ranks("typed_box", &[1, 2, 4], check_typed_box);
}
