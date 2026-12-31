//! A bad checkpoint or particle position on one rank must stop all ranks with the same message.

use std::{
    any::TypeId,
    fs::{self, File},
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    Atom, AtomDataRegistry, AtomPlugin, CommResource, CommunicationPlugin, Config, Domain,
    DomainPlugin, Input, NeighborPlugin, ParticleSimScheduleSet, ParticleStore, RunPlugin,
    ScheduleSetupSet, DOMAIN_READ_INPUT,
};
use soil_print::PrintPlugin;
use soil_verlet::VelocityVerletPlugin;

const STEPS: usize = 6;
const FAULT_STEP: usize = 3;
const TIME_LIMIT: Duration = Duration::from_secs(30);
/// Printed by a rank that reaches the time limit, and the name of the file it leaves.
const DEADLOCK: &str = "rank does not end";

/// Axis and value of the bad position, and whether only the y axis is periodic.
const POSITIONS: [(&str, usize, f64, bool); 10] = [
    ("plus_infinity", 0, f64::INFINITY, false),
    ("minus_infinity", 0, f64::NEG_INFINITY, false),
    ("nan", 2, f64::NAN, false),
    ("too_far", 1, 1e30, true),
    ("one_axis_plus", 1, f64::INFINITY, true),
    ("one_axis_minus", 1, f64::NEG_INFINITY, true),
    ("nan_one_axis", 1, f64::NAN, true),
    ("fixed_plus", 0, f64::INFINITY, true),
    ("fixed_minus", 2, f64::NEG_INFINITY, true),
    ("fixed_nan", 2, f64::NAN, true),
];

fn build(ranks: i32, case: &str, dir: &Path) -> App {
    let position = [("outside", 0, 1e3, true)]
        .into_iter()
        .chain(POSITIONS)
        .find(|p| p.0 == case);
    let other = if position.is_some_and(|p| p.3) {
        "fixed"
    } else {
        "periodic"
    };
    let [px, py] = if ranks == 4 { [2, 2] } else { [ranks, 1] };
    let mut app = App::new();
    app.add_resource(Config::from_str(&format!(
        r#"
[domain]
x_high = 8.0
y_high = 8.0
z_high = 8.0
boundary_x = "{other}"
boundary_z = "{other}"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = 1
[neighbor]
skin_fraction = 1.2
bin_size = 1.2
[restart]
format = "json"
interval = {interval}
read = {read}
[[run]]
steps = {STEPS}
"#,
        interval = if case == "write" { STEPS - 1 } else { 0 },
        read = case == "read",
    )));
    app.add_resource(Input {
        filename: String::new(),
        output_dir: Some(dir.to_str().unwrap().into()),
    });
    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PrintPlugin);
    app.add_setup_system(
        (|mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>, domain: Res<Domain>| {
            atoms.dt = 1e-2;
            for tag in 0..64u32 {
                let cell = [tag % 4, tag / 4 % 4, tag / 16];
                let pos = cell.map(|c| 2.0 * f64::from(c) + 1.0);
                if (0..3).any(|d| {
                    pos[d] < domain.sub_domain_low[d] || pos[d] >= domain.sub_domain_high[d]
                }) {
                    continue;
                }
                ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(64)
                    .unwrap();
                let i = atoms.len() - 1;
                atoms.tag[i] = tag;
                atoms.pos[i] = pos;
                atoms.vel[i] = [0.5, 0.25, 0.125];
                atoms.mass[i] = 1.0;
                atoms.inv_mass[i] = 1.0;
                atoms.cutoff_radius[i] = 0.5;
            }
        })
        .after(DOMAIN_READ_INPUT),
        ScheduleSetupSet::Setup,
    );
    let mut step = 0;
    let nan = case == "write";
    app.add_update_system(
        move |mut atoms: ResMut<Atom>, comm: Res<CommResource>| {
            step += 1;
            if comm.rank() != comm.size() - 1 {
                return;
            }
            let i = atoms.nlocal() as usize / 2;
            if nan && step == STEPS {
                atoms.vel[i][0] = f64::NAN;
            }
            if let (Some((_, axis, value, _)), FAULT_STEP) = (position, step) {
                atoms.pos[i][axis] = value;
                println!("fault in particle {}", atoms.tag[i]);
            }
        },
        // Positions are bad after the drift of a step, velocities when it writes a checkpoint.
        if nan {
            ParticleSimScheduleSet::FinalIntegration
        } else {
            ParticleSimScheduleSet::PostInitialIntegration
        },
    );
    app
}

/// Runs `case` on this rank and saves the message that stopped it.
fn run_rank(ranks: i32, case: &str, dir: &Path) {
    let marker = dir.join(DEADLOCK);
    std::thread::spawn(move || {
        std::thread::sleep(TIME_LIMIT);
        fs::write(marker, "").unwrap();
        eprintln!("{DEADLOCK}");
        std::process::exit(124);
    });
    let mut app = build(ranks, case, dir);
    let rank = {
        let cell = app.resource_cell(TypeId::of::<CommResource>()).unwrap();
        let comm = cell.borrow();
        comm.downcast_ref::<CommResource>().unwrap().rank()
    };
    let message = match catch_unwind(AssertUnwindSafe(|| app.try_start())) {
        Ok(Ok(())) => {
            let cell = app.resource_cell(TypeId::of::<Atom>()).unwrap();
            let atoms = cell.borrow();
            println!("holds {}", atoms.downcast_ref::<Atom>().unwrap().nlocal());
            String::new()
        }
        Ok(Err(error)) => error.to_string(),
        Err(panic) => match panic.downcast::<String>() {
            Ok(message) => *message,
            Err(panic) => panic.downcast::<&str>().unwrap().to_string(),
        },
    };
    fs::write(dir.join(format!("message_{rank}")), &message).unwrap();
    // A panic leaves MPI open; a returned error has closed it.
    if !message.is_empty() {
        std::process::exit(1);
    }
}

/// The message on every rank, and standard output.
fn launch(dir: &Path, ranks: i32, case: &str) -> (Vec<String>, String) {
    for _ in 0..3 {
        if let Some(result) = attempt(dir, ranks, case) {
            return result;
        }
        println!("{case}, {ranks} ranks: mpirun does not end, although no rank hangs");
    }
    panic!("{case}, {ranks} ranks: mpirun does not end");
}

/// One launch; `None` if `mpirun` itself hangs after its ranks have ended.
fn attempt(dir: &Path, ranks: i32, case: &str) -> Option<(Vec<String>, String)> {
    let log = |name: &str| dir.join(name);
    // Bounded memory, as a rank that loops over a bad position could also fill it.
    let mut child = Command::new("sh")
        .args(["-c", "ulimit -v 4000000; exec mpirun \"$@\"", "sh"])
        .args(["--oversubscribe", "-np", &ranks.to_string()])
        .arg(std::env::current_exe().unwrap())
        .args(["--rank-run", &ranks.to_string(), case])
        .arg(dir)
        .stdout(File::create(log("stdout")).unwrap())
        .stderr(File::create(log("stderr")).unwrap())
        .spawn()
        .unwrap();
    let start = Instant::now();
    let mut ended = true;
    while child.try_wait().unwrap().is_none() {
        if start.elapsed() > TIME_LIMIT + Duration::from_secs(15) {
            child.kill().unwrap();
            child.wait().unwrap();
            ended = false;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let read = |name: &str| String::from_utf8_lossy(&fs::read(log(name)).unwrap()).into_owned();
    let stderr = read("stderr");
    let hangs = stderr.contains(DEADLOCK) || log(DEADLOCK).exists();
    assert!(!hangs, "{case}, {ranks} ranks: {DEADLOCK}\n{stderr}");
    let messages = (0..ranks)
        .map(|rank| {
            let file = log(&format!("message_{rank}"));
            let message = fs::read_to_string(&file)
                .unwrap_or_else(|_| panic!("{case}: no message from rank {rank}\n{stderr}"));
            fs::remove_file(file).unwrap();
            message
        })
        .collect();
    ended.then(|| (messages, read("stdout")))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let [_, flag, ranks, case, dir] = args.as_slice() {
        if flag == "--rank-run" {
            return run_rank(ranks.parse().unwrap(), case, Path::new(dir));
        }
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("mpi_nonfinite_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    for ranks in [1, 2, 4] {
        let last = ranks - 1;
        let (messages, _) = launch(&dir, ranks, "clean");
        assert!(messages.iter().all(String::is_empty), "{messages:?}");

        let (messages, _) = launch(&dir, ranks, "write");
        assert!(messages.iter().all(String::is_empty), "{messages:?}");
        let (messages, _) = launch(&dir, ranks, "read");
        let file = format!("restart_{}_rank{last}.json", STEPS - 1);
        assert!(messages[0].contains(&file), "{ranks} ranks: {messages:?}");
        assert!(messages.iter().all(|m| *m == messages[0]), "{messages:?}");
        println!("read, {ranks} ranks: {}", messages[0]);
        fs::remove_dir_all(dir.join("restart")).unwrap();

        // A finite position outside a fixed end removes the particle, as before.
        let (messages, stdout) = launch(&dir, ranks, "outside");
        assert!(messages.iter().all(String::is_empty), "{messages:?}");
        let held = stdout.lines().filter_map(|l| l.strip_prefix("holds "));
        let held: usize = held.map(|n| n.parse::<usize>().unwrap()).sum();
        assert_eq!(held, 63, "{ranks} ranks: particles left");

        for (case, ..) in POSITIONS {
            let (messages, stdout) = launch(&dir, ranks, case);
            let (_, tag) = stdout.split_once("fault in particle ").unwrap();
            let tag = tag.split_whitespace().next().unwrap();
            let expected = format!("particle {tag} ");
            assert!(
                messages[0].contains(&expected) && messages[0].contains("position"),
                "{case}, {ranks} ranks: expected '{expected}' in {messages:?}"
            );
            assert!(messages.iter().all(|m| *m == messages[0]), "{messages:?}");
            println!("{case}, {ranks} ranks: {}", messages[0]);
        }
    }
    fs::remove_dir_all(&dir).unwrap();
}
