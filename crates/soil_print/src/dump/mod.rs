use std::fs;

use grass_scheduler::prelude::*;
use serde::{Deserialize, Serialize};
use soil_core::{Atom, AtomDataRegistry, CommResource, Domain, Input, RunConfig, RunState};

use crate::registry::{BoxInfo, DumpFrame, DumpRegistry};

pub(crate) mod formats;
pub(crate) use formats::{write_dump_binary, write_dump_lammps, write_dump_text};

fn default_dump_format() -> String {
    "text".to_string()
}

/// TOML `[dump]` configuration for per-atom dump output.
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct DumpConfig {
    /// Write dump every N steps (`0` disables output).
    #[serde(default)]
    pub interval: usize,
    /// Output format name (`"text"`, `"binary"`, `"lammps"`, or a registered format).
    #[serde(default = "default_dump_format")]
    pub format: String,
    /// Write one file per MPI rank instead of gathering to rank 0.
    #[serde(default)]
    pub per_rank: bool,
    /// Include ghost atoms, flagged with an `IsGhost` column.
    #[serde(default)]
    pub ghost: bool,
}

impl Default for DumpConfig {
    fn default() -> Self {
        DumpConfig {
            interval: 0,
            format: "text".to_string(),
            per_rank: false,
            ghost: false,
        }
    }
}

/// Sync global box bounds and periodicity from [`Domain`] into [`DumpRegistry`].
pub fn sync_dump_box(domain: Res<Domain>, dump_registry: Res<DumpRegistry>) {
    dump_registry.set_box(BoxInfo {
        low: domain.boundaries_low,
        high: domain.boundaries_high,
        periodic: [
            domain.is_periodic(0),
            domain.is_periodic(1),
            domain.is_periodic(2),
        ],
    });
}

/// Write per-atom dump files at the configured interval.
#[allow(clippy::too_many_arguments)]
pub fn dump_atoms(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    run_state: Res<RunState>,
    comm: Res<CommResource>,
    input: Res<Input>,
    dump_config: Res<DumpConfig>,
    run_config: Res<RunConfig>,
    scheduler_manager: Res<SchedulerManager>,
    dump_registry: Res<DumpRegistry>,
) {
    let stage = run_config.current_stage(scheduler_manager.index);
    let interval = stage
        .overrides
        .get("dump_interval")
        .and_then(|v| v.as_integer())
        .and_then(|i| usize::try_from(i).ok())
        .unwrap_or(dump_config.interval);
    if interval == 0 {
        return;
    }
    let step = run_state.total_cycle;
    if !step.is_multiple_of(interval) {
        return;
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
        eprintln!("WARNING: Dump write failed at step {}: {}", step, e);
    }
}

#[allow(clippy::useless_conversion)]
pub(crate) fn dump_atoms_inner(
    atoms: &Atom,
    registry: &AtomDataRegistry,
    comm: &CommResource,
    step: usize,
    input: &Input,
    dump_config: &DumpConfig,
    dump_reg: &DumpRegistry,
) -> std::io::Result<()> {
    let base_dir = match input.output_dir.as_deref() {
        Some(dir) => format!("{}/dump", dir),
        None => "dump".to_string(),
    };

    let scalar_data: Vec<(String, Vec<f64>)> = dump_reg
        .scalar_fns
        .borrow()
        .iter()
        .map(|(name, f)| (name.clone(), f(atoms, registry)))
        .collect();
    let vector_data: Vec<(String, Vec<[f64; 3]>)> = dump_reg
        .vector_fns
        .borrow()
        .iter()
        .map(|(name, f)| (name.clone(), f(atoms, registry)))
        .collect();

    let nlocal = atoms.nlocal() as usize;
    let count = if dump_config.ghost {
        atoms.len()
    } else {
        nlocal
    };
    let mut frame = DumpFrame {
        step,
        box_info: dump_reg.box_info(),
        is_ghost: dump_config.ghost.then(|| Vec::with_capacity(count)),
        ..Default::default()
    };
    frame.tag.reserve(count);
    frame.atom_type.reserve(count);
    frame.pos.reserve(count);
    frame.vel.reserve(count);
    frame.force.reserve(count);
    frame.radius.reserve(count);
    for i in 0..count {
        frame.tag.push(u64::from(atoms.tag[i]));
        frame.atom_type.push(u64::from(atoms.atom_type[i]));
        frame.pos.push([
            f64::from(atoms.pos[i][0]),
            f64::from(atoms.pos[i][1]),
            f64::from(atoms.pos[i][2]),
        ]);
        frame.vel.push([
            f64::from(atoms.vel[i][0]),
            f64::from(atoms.vel[i][1]),
            f64::from(atoms.vel[i][2]),
        ]);
        frame.force.push([
            f64::from(atoms.force[i][0]),
            f64::from(atoms.force[i][1]),
            f64::from(atoms.force[i][2]),
        ]);
        frame.radius.push(f64::from(atoms.cutoff_radius[i]));
        if let Some(g) = &mut frame.is_ghost {
            g.push(i >= nlocal);
        }
    }
    let pad_scalar = |data: &[f64]| {
        (0..count)
            .map(|i| data.get(i).copied().unwrap_or(0.0))
            .collect()
    };
    let pad_vector = |data: &[[f64; 3]]| {
        (0..count)
            .map(|i| data.get(i).copied().unwrap_or([0.0; 3]))
            .collect()
    };
    frame.scalars = scalar_data
        .iter()
        .map(|(n, d)| (n.clone(), pad_scalar(d)))
        .collect();
    frame.vectors = vector_data
        .iter()
        .map(|(n, d)| (n.clone(), pad_vector(d)))
        .collect();

    if dump_config.per_rank {
        frame.path_stem = format!("{}/dump_{}_rank{}", base_dir, step, comm.rank());
        fs::create_dir_all(&base_dir)?;
        write_frame(dump_reg, dump_config, &frame)?;
    } else {
        let is_root = gather_frame_to_root(comm, &mut frame);
        if is_root {
            frame.path_stem = format!("{}/dump_{}", base_dir, step);
            fs::create_dir_all(&base_dir)?;
            write_frame(dump_reg, dump_config, &frame)?;
        }
    }
    Ok(())
}

fn write_frame(
    dump_reg: &DumpRegistry,
    dump_config: &DumpConfig,
    frame: &DumpFrame,
) -> std::io::Result<()> {
    match dump_reg.write_format(&dump_config.format, frame) {
        Some(res) => res?,
        None => eprintln!(
            "WARNING: unknown dump format '{}' — no writer registered (available: {})",
            dump_config.format,
            dump_reg.format_names().join(", ")
        ),
    }
    Ok(())
}

fn gather_frame_to_root(comm: &CommResource, frame: &mut DumpFrame) -> bool {
    let size = comm.size();
    if size <= 1 {
        return true;
    }
    if comm.rank() == 0 {
        for src in 1..size {
            let buf = comm.0.recv_f64(src);
            frame.push_unpacked(&buf);
        }
        true
    } else {
        comm.0.send_f64(0, &frame.pack());
        false
    }
}
