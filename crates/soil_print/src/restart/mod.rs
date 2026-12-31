use std::fs;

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

/// Validate that the latest restart checkpoint for this rank is readable and decodes.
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
    let Some(step) = find_latest_restart_step(&base_dir, comm.rank(), ext) else {
        return Ok(());
    };
    let filename = format!("{base_dir}/restart_{step}_rank{}.{ext}", comm.rank());
    read_restart_file(&filename, ext)?;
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
    let data = RestartData::from_atoms(&atoms, &registry, step);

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
    let data = RestartData::from_atoms(&atoms, &registry, step);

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
    restore_static_groups(&data.static_groups, &atoms, &registry)
        .unwrap_or_else(|error| panic!("restart file '{filename}': {error}"));

    // The file holds the number of the last step done; the run continues with the next one.
    run_state.total_cycle = total_cycle + 1;
    if rank == 0 {
        println!("Restart: loaded {} atoms from step {}", n, total_cycle);
    }
}
