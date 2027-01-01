//! MPI differential test: pairs, forces, trajectories and groups must match a serial run.

use std::{any::TypeId, process::ExitCode};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use rand::{rngs::StdRng, Rng, SeedableRng};
use soil_core::{
    finalize_mpi, Atom, AtomDataRegistry, AtomPlugin, CommResource, CommState, CommTopology,
    CommunicationPlugin, Config, Domain, DomainPlugin, GroupPlugin, GroupRegistry,
    LoadBalancePlugin, Neighbor, NeighborPlugin, ParticleSimScheduleSet, ParticleStore, RunPlugin,
    ScheduleSetupSet, SingleProcessComm, DECIDE_REBUILD, DOMAIN_READ_INPUT, EXCHANGE, PBC,
};
use soil_verlet::VelocityVerletPlugin;

const BOX: f64 = 12.0;
const ATOMS: usize = 240;
const SKIN: f64 = 1.1;
const STEPS: usize = 60;
const COMPARE_EVERY: usize = 5;
const TOLERANCE: f64 = 1e-9;

#[derive(Clone, Copy, Debug)]
enum Radii {
    /// Random sizes everywhere.
    Mixed,
    /// Small on the left, large on the right, so single ranks see one size only.
    Segregated,
}

const BALANCE_EVERY: usize = 9;

/// What triggers neighbor rebuilds besides displacement.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Trigger {
    Displacement,
    /// `sort_every = 7`.
    ForcedSort,
    /// Rebalance every [`BALANCE_EVERY`] steps, starting from a density gradient along x.
    LoadBalance,
}

#[derive(Clone, Copy, Debug)]
struct Case {
    radii: Radii,
    boundary: &'static str,
    /// Largest cutoff radius.
    radius: f64,
    newton: bool,
    trigger: Trigger,
    /// Largest distance between an atom and the point that decides its owner.
    displacement: f64,
}

#[derive(Clone, Copy)]
struct Particle {
    pos: [f64; 3],
    vel: [f64; 3],
    radius: f64,
}

fn particles(case: &Case) -> Vec<Particle> {
    let mut rng = StdRng::seed_from_u64(20261222);
    (0..ATOMS)
        .map(|_| {
            let mut pos: [f64; 3] = std::array::from_fn(|_| rng.random_range(0.0..BOX));
            if case.trigger == Trigger::LoadBalance {
                pos[0] = BOX * (pos[0] / BOX).powf(1.3);
            }
            let scale = match case.radii {
                Radii::Mixed => rng.random_range(0.15..1.0),
                Radii::Segregated if pos[0] < BOX / 2.0 => 0.2,
                Radii::Segregated => 1.0,
            };
            // Fixed boundaries delete escaping atoms, so start away from the walls.
            let margin = if case.boundary == "fixed" { 0.1 } else { 0.0 };
            Particle {
                pos: pos.map(|x| margin * BOX + x * (1.0 - 2.0 * margin)),
                vel: std::array::from_fn(|_| rng.random_range(-2.0..2.0)),
                radius: case.radius * scale,
            }
        })
        .collect()
}

/// Vector from the point that decides an atom's owner to the atom, as in a rigid body.
fn owner_offset(tag: u32, displacement: f64) -> [f64; 3] {
    let unit = [0.819172513, 0.671043607, 0.549700478].map(|g| (g * f64::from(tag + 1)) % 1.0);
    unit.map(|u| (2.0 * u - 1.0) * displacement / 3f64.sqrt())
}

/// Moves local atoms by `sign` times their owner offset on rebuild steps, so that owner points
/// are wrapped and migrated.
fn shift_by_owner_offset(
    displacement: f64,
    sign: f64,
) -> impl Fn(ResMut<Atom>, Res<CurrentState<CommState>>) {
    move |mut atoms, state| {
        if state.0 != CommState::FullRebuild {
            return;
        }
        for i in 0..atoms.nlocal() as usize {
            let offset = owner_offset(atoms.tag[i], displacement);
            for (x, o) in atoms.pos[i].iter_mut().zip(offset) {
                *x += sign * o;
            }
        }
    }
}

fn linear_repulsion(mut atoms: ResMut<Atom>, neighbor: Res<Neighbor>) {
    for (i, j) in neighbor.pairs(atoms.nlocal() as usize) {
        let d: [f64; 3] = std::array::from_fn(|k| atoms.pos[j][k] - atoms.pos[i][k]);
        let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
        let overlap = atoms.cutoff_radius[i] + atoms.cutoff_radius[j] - r;
        if overlap > 0.0 {
            for (k, dk) in d.iter().enumerate() {
                atoms.force[i][k] -= overlap * dk / r;
                if neighbor.newton {
                    atoms.force[j][k] += overlap * dk / r;
                }
            }
        }
    }
}

fn build(case: Case, decomp: [i32; 3], serial: bool) -> App {
    let Case {
        boundary, newton, ..
    } = case;
    let [px, py, pz] = decomp;
    // Walls delete escaped atoms on rebuild steps, so there the serial run must sort too.
    let sorts = !serial || boundary == "fixed";
    let sort_every = if case.trigger == Trigger::ForcedSort && sorts {
        7
    } else {
        0
    };
    let mut app = App::new();
    app.add_resource(Config::from_str(&format!(
        r#"
[domain]
x_high = {BOX:?}
y_high = {BOX:?}
z_high = {BOX:?}
boundary_x = "{boundary}"
boundary_y = "{boundary}"
boundary_z = "{boundary}"

[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[neighbor]
skin_fraction = {SKIN:?}
newton = {newton}
sort_every = {sort_every}

[[group]]
name = "slab"
region = {{ type = "block", min = [2, 0, 0], max = [7, 12, 12] }}
dynamic = false
"#
    )));
    if case.trigger == Trigger::LoadBalance && serial && boundary == "fixed" {
        // The same for the rebuilds after the borders have moved.
        app.add_update_system(
            |mut domain: ResMut<Domain>, mut step: Local<usize>| {
                *step += 1;
                domain.bounds_changed |= step.is_multiple_of(BALANCE_EVERY);
            },
            ParticleSimScheduleSet::PostInitialIntegration,
        );
    }
    app.add_plugins(AtomPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(VelocityVerletPlugin::new());
    if case.trigger == Trigger::LoadBalance && !serial {
        app.add_plugins(LoadBalancePlugin {
            every: BALANCE_EVERY,
            nbins: 48,
        });
    }
    if case.displacement > 0.0 {
        app.add_update_system(
            shift_by_owner_offset(case.displacement, -1.0)
                .after(DECIDE_REBUILD)
                .before(PBC),
            ParticleSimScheduleSet::PreExchange,
        );
        app.add_update_system(
            shift_by_owner_offset(case.displacement, 1.0).after(EXCHANGE),
            ParticleSimScheduleSet::Exchange,
        );
    }
    if serial {
        app.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    }
    app.add_setup_system(
        (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>, domain: Res<Domain>| {
            for (tag, p) in particles(&case).into_iter().enumerate() {
                let owned = (0..3).all(|d| {
                    p.pos[d] >= domain.sub_domain_low[d] && p.pos[d] < domain.sub_domain_high[d]
                });
                if !owned {
                    continue;
                }
                ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(ATOMS as u64)
                    .expect("seed atom");
                let i = atoms.len() - 1;
                atoms.tag[i] = tag as u32;
                let offset = owner_offset(atoms.tag[i], case.displacement);
                atoms.pos[i] = std::array::from_fn(|d| p.pos[d] + offset[d]);
                atoms.vel[i] = p.vel;
                atoms.cutoff_radius[i] = p.radius;
            }
            atoms.dt = 5e-3;
        })
        .after(DOMAIN_READ_INPUT),
        ScheduleSetupSet::Setup,
    );
    app.add_update_system(linear_repulsion, ParticleSimScheduleSet::Force);
    app.prepare();
    app
}

/// One row per neighbor-list entry: `[tag_a, tag_b, dx, dy, dz]` with `tag_a <= tag_b`.
type Pair = [f64; 5];
/// One row per owned atom: `[tag, in_slab, x, y, z, fx, fy, fz]`.
type Row = [f64; 8];

struct Snapshot {
    pairs: Vec<Pair>,
    atoms: Vec<Row>,
    /// Whether this step rebuilt the neighbor list.
    rebuilt: bool,
}

fn pair(tags: [u32; 2], d: [f64; 3]) -> Pair {
    let first = d.into_iter().find(|x| x.abs() > 1e-6).unwrap_or(0.0);
    let flip = tags[0] > tags[1] || (tags[0] == tags[1] && first < 0.0);
    let sign = if flip { -1.0 } else { 1.0 };
    let (a, b) = (tags[0].min(tags[1]), tags[0].max(tags[1]));
    [a as f64, b as f64, sign * d[0], sign * d[1], sign * d[2]]
}

/// Identifies a pair and its periodic image independently of rounding noise.
fn pair_key(p: &Pair) -> [i64; 5] {
    [p[0], p[1], p[2] * 1e3, p[3] * 1e3, p[4] * 1e3].map(|x| x.round() as i64)
}

/// Concatenates every rank's rows on rank 0.
fn gather<const N: usize>(comm: &CommResource, rows: Vec<[f64; N]>) -> Vec<[f64; N]> {
    if comm.rank() != 0 {
        comm.send_f64(0, rows.as_flattened());
        return Vec::new();
    }
    let mut all = rows;
    for source in 1..comm.size() {
        let received = comm.recv_f64(source);
        all.extend_from_slice(received.as_chunks::<N>().0);
    }
    all
}

fn snapshot(app: &App) -> Snapshot {
    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let neighbor = app.get_resource_ref::<Neighbor>().unwrap();
    let groups = app.get_resource_ref::<GroupRegistry>().unwrap();
    let comm = app.get_resource_ref::<CommResource>().unwrap();
    let nlocal = atoms.nlocal() as usize;
    let slab = groups.expect("slab");
    assert_eq!(slab.mask.len(), nlocal);
    assert_eq!(slab.count, slab.mask.iter().filter(|&&m| m).count());

    let pairs = neighbor
        .pairs(nlocal)
        .map(|(i, j)| {
            let d = std::array::from_fn(|k| atoms.pos[j][k] - atoms.pos[i][k]);
            pair([atoms.tag[i], atoms.tag[j]], d)
        })
        .collect();
    let rows = (0..nlocal)
        .map(|i| {
            let ([x, y, z], [fx, fy, fz]) = (atoms.pos[i], atoms.force[i]);
            let member = f64::from(u8::from(slab.mask[i]));
            [atoms.tag[i] as f64, member, x, y, z, fx, fy, fz]
        })
        .collect();
    let mut pairs = gather(&comm, pairs);
    pairs.sort_by_key(pair_key);
    let mut atoms = gather(&comm, rows);
    atoms.sort_by(|a, b| a[0].total_cmp(&b[0]));
    Snapshot {
        pairs,
        atoms,
        rebuilt: neighbor.steps_since_build == 0,
    }
}

/// Every pair image within the skinned cutoff, found without any neighbor machinery.
fn brute_force_pairs(case: &Case, atoms: &[Row]) -> Vec<Pair> {
    let radii: Vec<f64> = particles(case).iter().map(|p| p.radius).collect();
    let range = if case.boundary == "periodic" {
        -1..=1
    } else {
        0..=0
    };
    let mut pairs = Vec::new();
    for a in atoms {
        for b in atoms {
            for sx in range.clone() {
                for sy in range.clone() {
                    for sz in range.clone() {
                        let shift = [sx, sy, sz];
                        if a[0] == b[0] && shift == [0; 3] {
                            continue;
                        }
                        let d: [f64; 3] =
                            std::array::from_fn(|k| b[k + 2] - a[k + 2] + BOX * shift[k] as f64);
                        let cutoff = SKIN * (radii[a[0] as usize] + radii[b[0] as usize]);
                        if d.iter().map(|x| x * x).sum::<f64>() < cutoff * cutoff {
                            pairs.push(pair([a[0] as u32, b[0] as u32], d));
                        }
                    }
                }
            }
        }
    }
    pairs.sort_by_key(pair_key);
    pairs
}

/// Checks that `pairs` holds every reference pair exactly `copies` times and nothing else.
fn compare_pairs(pairs: &[Pair], reference: &[Pair], copies: usize) -> Result<(), String> {
    let mut expected: Vec<_> = reference.iter().map(pair_key).collect();
    expected.dedup();
    let keys: Vec<_> = pairs.iter().map(pair_key).collect();
    let wanted: Vec<_> = expected
        .iter()
        .flat_map(|key| std::iter::repeat_n(*key, copies))
        .collect();
    if keys == wanted {
        return Ok(());
    }
    let mut unique = keys.clone();
    unique.dedup();
    let missing = expected.iter().filter(|k| unique.binary_search(k).is_err());
    let spurious = unique.iter().filter(|k| expected.binary_search(k).is_err());
    Err(format!(
        "{} list entries, expected {}: {} pairs missing, {} spurious",
        keys.len(),
        wanted.len(),
        missing.count(),
        spurious.count()
    ))
}

fn compare_atoms(case: &Case, atoms: &[Row], reference: &[Row]) -> Result<f64, String> {
    if atoms.len() != reference.len() {
        return Err(format!("{} atoms, not {}", atoms.len(), reference.len()));
    }
    let mut worst = 0.0f64;
    for (a, b) in atoms.iter().zip(reference) {
        if a[..2] != b[..2] {
            return Err(format!(
                "tag or group differs: {:?} and {:?}",
                &a[..2],
                &b[..2]
            ));
        }
        for (column, (x, y)) in a.iter().zip(b).enumerate().skip(2) {
            let mut error = (x - y).abs();
            // The runs may wrap an atom at different steps.
            if column < 5 && case.boundary == "periodic" {
                error = error.min((error - BOX).abs());
            }
            worst = worst.max(error / y.abs().max(1.0));
        }
    }
    if worst > TOLERANCE {
        return Err(format!("position or force error {worst:.1e}"));
    }
    Ok(worst)
}

struct Report {
    hops: [i32; 3],
    pairs: usize,
    error: f64,
    /// Whether this rank's set of owned atoms changed during the run.
    migrated: bool,
    /// Whether this rank held a local atom outside its sub-domain at a rebuild.
    outside: bool,
}

fn holds_outside_atom(app: &App) -> bool {
    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let domain = app.get_resource_ref::<Domain>().unwrap();
    let neighbor = app.get_resource_ref::<Neighbor>().unwrap();
    neighbor.last_build_pos[..atoms.nlocal() as usize]
        .iter()
        .any(|p| {
            (0..3).any(|d| p[d] < domain.sub_domain_low[d] || p[d] >= domain.sub_domain_high[d])
        })
}

/// Runs the case in parallel and serially; only rank 0 sees gathered data and mismatches.
fn run_case(case: Case, decomp: [i32; 3]) -> Result<Report, String> {
    let mut parallel = build(case, decomp, false);
    let mut serial = build(case, [1; 3], true);
    let rank = parallel.get_resource_ref::<CommResource>().unwrap().rank();
    let mut report = Report {
        hops: [0; 3],
        pairs: 0,
        error: 0.0,
        migrated: false,
        outside: false,
    };
    let mut outcome = Ok(());
    let mut first_tags = Vec::new();
    for step in 0..STEPS {
        parallel.run();
        serial.run();
        report.outside |= holds_outside_atom(&parallel);
        let tags = {
            let atoms = parallel.get_resource_ref::<Atom>().unwrap();
            let mut tags = atoms.tag[..atoms.nlocal() as usize].to_vec();
            tags.sort_unstable();
            tags
        };
        if step == 0 {
            first_tags = tags;
        } else {
            report.migrated |= tags != first_tags;
        }
        if case.trigger == Trigger::Displacement && step % COMPARE_EVERY != 0 {
            continue;
        }
        let measured = snapshot(&parallel);
        let reference = snapshot(&serial);
        if rank != 0 || outcome.is_err() {
            continue;
        }
        let copies = if case.newton { 1 } else { 2 };
        outcome = (|| {
            if step == 0 {
                let exact = brute_force_pairs(&case, &reference.atoms);
                compare_pairs(&reference.pairs, &exact, copies)
                    .map_err(|e| format!("serial against brute force: {e}"))?;
                report.pairs = exact.len() / 2;
            }
            if case.trigger == Trigger::Displacement {
                compare_pairs(&measured.pairs, &reference.pairs, copies)?;
            } else if measured.rebuilt {
                let exact = brute_force_pairs(&case, &measured.atoms);
                compare_pairs(&measured.pairs, &exact, copies)?;
            }
            report.error =
                report
                    .error
                    .max(compare_atoms(&case, &measured.atoms, &reference.atoms)?);
            Ok(())
        })()
        .map_err(|e: String| format!("step {step}: {e}"));
    }
    report.hops = parallel.get_resource_ref::<CommTopology>().unwrap().maxneed;
    outcome.map(|()| report)
}

fn world_rank_and_size() -> (i32, i32) {
    let mut app = App::new();
    app.add_resource(Config::from_str(""));
    app.add_plugins(CommunicationPlugin);
    let cell = app.resource_cell(TypeId::of::<CommResource>()).unwrap();
    let comm = cell.borrow();
    let comm = comm.downcast_ref::<CommResource>().unwrap();
    (comm.rank(), comm.size())
}

fn main() -> ExitCode {
    let (rank, size) = world_rank_and_size();
    let decomps: &[[i32; 3]] = match size {
        1 => &[[1, 1, 1]],
        2 => &[[2, 1, 1], [1, 2, 1]],
        4 => &[[4, 1, 1], [2, 2, 1]],
        size => panic!("rank_differential runs on 1, 2 or 4 ranks, not {size}"),
    };

    let mut failures = 0;
    let mut migrated = false;
    let mut outside = false;
    for &decomp in decomps {
        // The largest cutoff is a fraction below or above the narrowest sub-domain.
        let width = BOX / decomp.into_iter().max().unwrap().max(2) as f64;
        for (reach, fraction) in [("below", 0.6), ("above", 1.4)] {
            for boundary in ["fixed", "periodic"] {
                for radii in [Radii::Mixed, Radii::Segregated] {
                    for newton in [true, false] {
                        for trigger in [
                            Trigger::Displacement,
                            Trigger::ForcedSort,
                            Trigger::LoadBalance,
                        ] {
                            // Only the borders along x are moved.
                            if trigger == Trigger::LoadBalance && decomp[0] < 2 {
                                continue;
                            }
                            for displacement in [0.0, 0.35 * width] {
                                let case = Case {
                                    radii,
                                    boundary,
                                    radius: fraction * width / (2.0 * SKIN),
                                    newton,
                                    trigger,
                                    displacement,
                                };
                                let label = format!(
                                    "{decomp:?} cutoff {reach} width, {boundary}, {radii:?}, newton={newton}, {trigger:?}, displaced by {displacement}"
                                );
                                match run_case(case, decomp) {
                                    Ok(report) => {
                                        migrated |= report.migrated;
                                        outside |= displacement > 0.0 && report.outside;
                                        if rank != 0 {
                                            continue;
                                        }
                                        println!(
                                            "RESULT ok   {label}: hops={:?} pairs={} error={:.1e}",
                                            report.hops, report.pairs, report.error
                                        );
                                    }
                                    Err(error) => {
                                        failures += 1;
                                        println!("RESULT FAIL {label}: {error}");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    finalize_mpi();
    if size > 1 && !migrated {
        failures += 1;
        println!("RESULT FAIL no atom left rank {rank}, so migration was not exercised");
    }
    if !outside {
        failures += 1;
        println!("RESULT FAIL rank {rank} never held an atom outside its sub-domain");
    }
    if rank == 0 {
        println!("RESULT {failures} failing cases on {size} ranks");
    }
    if failures == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
