use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
};

use grass_scheduler::prelude::*;
use serde::Deserialize;
use soil_core::{
    restore_static_groups, Atom, AtomDataRegistry, CommResource, Input, ParticleStore, RunConfig,
    RunState,
};

use crate::{dump::dump_atoms_inner, DumpConfig, DumpRegistry};

pub(crate) mod serialization;
pub(crate) use serialization::{read_restart_file, write_restart_inner, RestartData};

fn default_restart_format() -> String {
    "bincode".to_string()
}

/// TOML `[restart]` configuration for checkpoint files.
#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct RestartConfig {
    /// Write restart every N steps (`0` disables output).
    #[serde(default)]
    pub interval: usize,
    /// Checkpoint format (`"bincode"` or `"json"`).
    #[serde(default = "default_restart_format")]
    pub format: String,
    /// Load the latest restart file at startup.
    #[serde(default)]
    pub read: bool,
}

impl Default for RestartConfig {
    fn default() -> Self {
        RestartConfig {
            interval: 0,
            format: "bincode".to_string(),
            read: false,
        }
    }
}

fn restart_base_dir(input: &Input) -> String {
    match input.output_dir.as_deref() {
        Some(dir) => format!("{}/restart", dir),
        None => "restart".to_string(),
    }
}

fn restart_ext(format: &str) -> &'static str {
    if format == "json" {
        "json"
    } else {
        "bin"
    }
}

fn find_latest_restart_step(base_dir: &str, rank: i32, ext: &str) -> Option<usize> {
    let suffix = format!("_rank{rank}.{ext}");
    fs::read_dir(base_dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().to_string();
            name.strip_prefix("restart_")
                .and_then(|tail| tail.strip_suffix(&suffix))
                .and_then(|step| step.parse::<usize>().ok())
        })
        .max()
}

/// What to do about checkpoints of another number of ranks; they may be the only copy of a run.
const ADVICE: &str = "restart on as many ranks; or check by date and size which run each file is \
                      from, and move only those you do not need to another folder";

/// Validate that this rank has a readable checkpoint of the newest step of any rank.
///
/// All ranks must call it. Without any checkpoint it succeeds, and the run starts afresh.
pub fn preflight_restart_input(
    restart_config: &RestartConfig,
    comm: &dyn soil_core::CommBackend,
    input: &Input,
) -> Result<(), String> {
    if !restart_config.read {
        return Ok(());
    }
    let base_dir = restart_base_dir(input);
    let ext = restart_ext(&restart_config.format);
    let own = find_latest_restart_step(&base_dir, comm.rank(), ext);
    let newest = -comm.all_reduce_min_f64(-own.map_or(-1.0, |step| step as f64));
    if newest < 0.0 {
        return Ok(());
    }
    let step = newest as usize;
    let file = |rank: i32| format!("{base_dir}/restart_{step}_rank{rank}.{ext}");
    let filename = file(comm.rank());
    let data = (own == Some(step))
        .then(|| read_restart_file(&filename, ext))
        .transpose();
    // Every rank takes part, also one without a readable file.
    let (tags, ranks) = match &data {
        Ok(Some(data)) => (data.tag.as_slice(), data.ranks as f64),
        _ => (&[][..], 0.0),
    };
    let most = -comm.all_reduce_min_f64(-ranks);
    let older = matches!(&data, Ok(Some(data)) if data.ranks == 0);
    let older = comm.all_reduce_sum_f64(f64::from(u8::from(older))) > 0.0;
    let same_run = if older {
        check_older_files(comm, tags, file, ext)
    } else {
        Ok(())
    };

    let count = |ranks: f64| match ranks {
        0.0 => "an unknown number of ranks".to_string(),
        1.0 => "1 rank".to_string(),
        _ => format!("{ranks} ranks"),
    };
    if data?.is_none() {
        return Err(format!(
            "restart file '{filename}' is missing; the files of this step were written by {}: {ADVICE}",
            count(most)
        ));
    }
    if ranks > 0.0 && ranks != f64::from(comm.size()) {
        return Err(format!(
            "restart file '{filename}' was written by {}, not by the present {}: {ADVICE}",
            count(ranks),
            comm.size()
        ));
    }
    same_run
}

/// Finds files of another run among checkpoints that do not record their number of ranks.
///
/// The share of repeated tags decides: a run can use single tags twice, and `natoms` counts only the
/// own insertions of a rank between thermo outputs. It cannot judge runs whose tags are all 0, nor a
/// left-over file with a single particle.
fn check_older_files(
    comm: &dyn soil_core::CommBackend,
    tags: &[u32],
    file: impl Fn(i32) -> String,
    ext: &str,
) -> Result<(), String> {
    if comm.rank() != 0 {
        let tags: Vec<f64> = tags.iter().map(|&tag| f64::from(tag)).collect();
        comm.send_f64(0, &tags);
        return Ok(());
    }
    let size = comm.size();
    let mut files: Vec<HashSet<u32>> = vec![tags.iter().copied().collect()];
    files.extend((1..size).map(|rank| comm.recv_f64(rank).iter().map(|&tag| tag as u32).collect()));
    // Files that hold each tag. A run can repeat single tags, a mixture repeats whole files.
    let mut holders: HashMap<u32, usize> = HashMap::new();
    for &tag in files.iter().flatten() {
        *holders.entry(tag).or_default() += 1;
    }
    let mostly_held = |tags: &HashSet<u32>, by: usize| {
        let held = tags
            .iter()
            .filter(|tag| holders.get(tag).is_some_and(|&n| n >= by));
        2 * held.count() > tags.len()
    };
    let twice = files
        .iter()
        .position(|tags| tags.len() > 1 && mostly_held(tags, 2));
    if let Some(rank) = twice {
        return Err(format!(
            "restart file '{}' holds mostly particles that other files of this step hold too, as \
             after runs on different numbers of ranks. Check by date and size which run each file \
             is from, and move those of the other run to another folder",
            file(rank as i32)
        ));
    }
    let surplus = (size..)
        .map(file)
        .take_while(|name| Path::new(name).exists());
    for name in surplus {
        let tags: HashSet<u32> = read_restart_file(&name, ext)?.tag.into_iter().collect();
        if !tags.is_empty() && !mostly_held(&tags, 1) {
            return Err(format!(
                "restart file '{name}' holds other particles, from a run on more ranks than the \
                 present {size}: {ADVICE}"
            ));
        }
    }
    Ok(())
}

/// Gives every rank the error of the lowest rank that has one; all ranks must call it.
pub(crate) fn agree(
    comm: &dyn soil_core::CommBackend,
    result: Result<(), String>,
) -> Result<(), String> {
    let (rank, size) = (comm.rank(), comm.size());
    let owner = comm.all_reduce_min_f64(f64::from(if result.is_err() { rank } else { size }));
    if owner == f64::from(size) {
        return Ok(());
    }
    let text = match result {
        Err(error) if f64::from(rank) == owner => error.into_bytes(),
        _ => Vec::new(),
    };
    let len = comm.all_reduce_sum_f64(text.len() as f64) as usize;
    let bytes = (0..len)
        .map(|i| comm.all_reduce_sum_f64(f64::from(text.get(i).copied().unwrap_or(0))) as u8)
        .collect();
    Err(String::from_utf8(bytes).expect("the bytes of a string"))
}

/// Write per-rank restart checkpoints at the configured interval.
#[allow(clippy::too_many_arguments)]
pub fn write_restart(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    run_state: Res<RunState>,
    comm: Res<CommResource>,
    input: Res<Input>,
    restart_config: Res<RestartConfig>,
    run_config: Res<RunConfig>,
    scheduler_manager: Res<SchedulerManager>,
) {
    let stage = run_config.current_stage(scheduler_manager.index);
    let interval = stage
        .overrides
        .get("restart_interval")
        .and_then(|v| v.as_integer())
        .and_then(|i| usize::try_from(i).ok())
        .unwrap_or(restart_config.interval);
    if interval == 0 {
        return;
    }
    let step = run_state.total_cycle;
    if !step.is_multiple_of(interval) {
        return;
    }

    let rank = comm.rank();
    let base_dir = restart_base_dir(&input);
    let data = RestartData::from_atoms(&atoms, &registry, step, comm.size());

    if let Err(e) = write_restart_inner(&data, &base_dir, step, rank, &restart_config) {
        eprintln!("WARNING: Restart write failed at step {}: {}", step, e);
    }
}

/// Write dump and restart files when a stage with `save_at_end = true` finishes.
#[allow(clippy::too_many_arguments)]
pub fn check_stage_end_save(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    run_state: Res<RunState>,
    comm: Res<CommResource>,
    input: Res<Input>,
    dump_config: Res<DumpConfig>,
    restart_config: Res<RestartConfig>,
    run_config: Res<RunConfig>,
    scheduler_manager: Res<SchedulerManager>,
    dump_registry: Res<DumpRegistry>,
) {
    let index = scheduler_manager.index;
    if index >= run_config.num_stages() {
        return;
    }
    let stage = run_config.current_stage(index);
    if !stage.save_at_end {
        return;
    }

    let remaining = run_state.cycle_remaining[index];
    if remaining == 0 {
        return;
    }

    // Runs before UPDATE_CYCLE, so cycle_count has not incremented for this step yet.
    let count = run_state.cycle_count[index];
    let is_last_step = count + 1 == remaining;
    let is_advancing = scheduler_manager.advance_requested;

    if !is_last_step && !is_advancing {
        return;
    }

    let step = run_state.total_cycle;
    let rank = comm.rank();
    let stage_label = stage.name.as_deref().unwrap_or("(unnamed)");

    if rank == 0 {
        println!(
            "Stage {} [{}] finished — saving dump + restart at step {}",
            index, stage_label, step
        );
    }

    if let Err(e) = dump_atoms_inner(
        &atoms,
        &registry,
        &comm,
        step,
        &input,
        &dump_config,
        &dump_registry,
    ) {
        eprintln!(
            "WARNING: Stage-end dump write failed at step {}: {}",
            step, e
        );
    }

    let base_dir = restart_base_dir(&input);
    let data = RestartData::from_atoms(&atoms, &registry, step, comm.size());

    if let Err(e) = write_restart_inner(&data, &base_dir, step, rank, &restart_config) {
        eprintln!(
            "WARNING: Stage-end restart write failed at step {}: {}",
            step, e
        );
    }
}

/// Load the latest restart file for this rank at startup and restore atom state.
pub fn read_restart(
    restart_config: Res<RestartConfig>,
    comm: Res<CommResource>,
    input: Res<Input>,
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    mut run_state: ResMut<RunState>,
) {
    if !restart_config.read {
        return;
    }

    let rank = comm.rank();
    let base_dir = restart_base_dir(&input);
    let ext = restart_ext(&restart_config.format);

    let Some(step) = find_latest_restart_step(&base_dir, rank, ext) else {
        if rank == 0 {
            println!("Restart: no restart files found in {}", base_dir);
        }
        return;
    };

    let filename = format!("{}/restart_{}_rank{}.{}", base_dir, step, rank, ext);
    if rank == 0 {
        println!("Restart: reading from {}", filename);
    }

    let data = read_restart_file(&filename, ext)
        .unwrap_or_else(|error| panic!("restart input changed after startup validation: {error}"));

    let (saved, registered) = (
        data.atom_data_buffers.len(),
        registry.pack_all_for_restart(0).len(),
    );
    assert!(
        saved == registered,
        "restart file '{filename}' holds {saved} per-atom data columns, but this run registers \
         {registered}; restart with the plugins and SOIL version that wrote it"
    );

    let n = data.tag.len();
    let natoms = data.natoms;
    let dt = data.dt;
    let total_cycle = data.total_cycle;
    let rows = data.to_local_atom_rows();

    ParticleStore::new(&mut atoms, &registry)
        .replace_from_restart_rows(natoms, dt, rows, &data.atom_data_buffers)
        .unwrap_or_else(|error| panic!("restart particle-store import failed: {error}"));
    if let Some(image) = data.values.get(serialization::IMAGE) {
        assert!(
            image.len() == 3 * n,
            "restart file '{filename}' holds {} image flags for {n} atoms",
            image.len()
        );
        for (atom, image) in atoms.image.iter_mut().zip(image.as_chunks::<3>().0) {
            *atom = image.map(|n| n as i32);
        }
    }
    registry.set_loaded_values(data.values.clone());
    restore_static_groups(&data.static_groups, &atoms, &registry)
        .unwrap_or_else(|error| panic!("restart file '{filename}': {error}"));

    // The file holds the number of the last step done; the run continues with the next one.
    run_state.total_cycle = total_cycle + 1;
    if rank == 0 {
        println!("Restart: loaded {} atoms from step {}", n, total_cycle);
    }
}
