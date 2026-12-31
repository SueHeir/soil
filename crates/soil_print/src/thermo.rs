use std::{collections::HashMap, time::Instant};

use grass_scheduler::prelude::*;
use serde::Deserialize;
use soil_core::{
    compute_ke, Atom, CommResource, GroupRegistry, Neighbor, RunConfig, RunState, VirialStress,
};

/// TOML `[thermo]` configuration for periodic console metrics.
#[derive(Deserialize, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct ThermoConfig {
    /// Column names (`"compute"` or `"compute/group"`); defaults to built-in set when `None`.
    #[serde(default)]
    pub columns: Option<Vec<String>>,
}

/// Parsed thermo column specification from config.
pub struct ThermoColumn {
    /// Original column string from config (e.g. `"ke/mobile"`).
    pub raw: String,
    /// Compute name portion (e.g. `"ke"`).
    pub compute_name: String,
    /// Optional atom group filter (e.g. `Some("mobile")`).
    pub group_name: Option<String>,
    /// Formatted header string for console display.
    pub header: String,
    /// Column display width in characters (minimum 12).
    pub width: usize,
}

pub(crate) fn parse_thermo_column(raw: &str) -> ThermoColumn {
    let parts: Vec<&str> = raw.splitn(2, '/').collect();
    let compute_name = parts[0].to_string();
    let group_name = parts.get(1).map(|s| s.to_string());

    let header = if let Some(ref g) = group_name {
        format!("{}/{}", capitalize(&compute_name), g)
    } else {
        capitalize(&compute_name)
    };

    let width = header.len().max(12);

    ThermoColumn {
        raw: raw.to_string(),
        compute_name,
        group_name,
        header,
        width,
    }
}

pub(crate) fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        None => String::new(),
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
    }
}

pub(crate) fn default_columns() -> Vec<String> {
    vec![
        "step".into(),
        "atoms".into(),
        "ke".into(),
        "neighbors".into(),
        "walltime".into(),
        "stepps".into(),
    ]
}

/// Runtime state for periodic thermo console output.
pub struct Thermo {
    /// Print thermo output every N steps (`0` disables output).
    pub interval: usize,
    /// Wall-clock timestamp of the last thermo print.
    pub start_time: Instant,
    /// Step number of the last thermo print.
    pub last_printed_step: usize,
    /// Parsed column specifications for output formatting.
    pub columns: Vec<ThermoColumn>,
    /// User-pushed named values available as thermo columns.
    pub values: HashMap<String, f64>,
}

impl Default for Thermo {
    fn default() -> Self {
        Self::new()
    }
}

impl Thermo {
    /// Create a `Thermo` resource with default interval of 100 steps.
    pub fn new() -> Self {
        Thermo {
            interval: 100,
            start_time: Instant::now(),
            last_printed_step: 0,
            columns: Vec::new(),
            values: HashMap::new(),
        }
    }

    /// Set a named value for inclusion in `[thermo] columns`.
    pub fn set(&mut self, name: &str, value: f64) {
        self.values.insert(name.to_string(), value);
    }
}

/// Initialize thermo columns, interval, and header at the start of each stage.
#[allow(clippy::too_many_arguments)]
pub fn setup_thermo(
    config: Res<RunConfig>,
    thermo_config: Res<ThermoConfig>,
    scheduler_manager: Res<SchedulerManager>,
    comm: Res<CommResource>,
    run_state: Res<RunState>,
    groups: Option<Res<GroupRegistry>>,
    mut thermo: ResMut<Thermo>,
    mut virial: Option<ResMut<VirialStress>>,
) {
    let index = scheduler_manager.index;
    if index >= config.num_stages() {
        return;
    }
    thermo.interval = config
        .current_stage(index)
        .overrides
        .get("thermo")
        .and_then(|v| v.as_integer())
        .and_then(|i| usize::try_from(i).ok())
        .unwrap_or(100);
    if let Some(ref mut v) = virial {
        v.set_interval(thermo.interval);
    }
    thermo.start_time = Instant::now();
    thermo.last_printed_step = run_state.total_cycle;

    if thermo.columns.is_empty() {
        let col_names = thermo_config
            .columns
            .clone()
            .unwrap_or_else(default_columns);
        thermo.columns = col_names.iter().map(|s| parse_thermo_column(s)).collect();
    }

    for col in thermo.columns.iter() {
        if let Some(ref gname) = col.group_name {
            match groups.as_ref() {
                Some(groups) => groups
                    .validate_name(gname, &format!("thermo column '{}'", col.raw))
                    .expect("thermo group references are validated by PrintPlugin::try_build"),
                None => {
                    panic!(
                        "thermo group plugin was not installed before validated thermo setup: {}",
                        col.raw
                    );
                }
            }
        }
    }

    if comm.rank() == 0 {
        println!();
        let header: String = thermo
            .columns
            .iter()
            .map(|c| format!("{:<width$}", c.header, width = c.width))
            .collect::<Vec<_>>()
            .join(" ");
        let total_width: usize = thermo.columns.iter().map(|c| c.width).sum::<usize>()
            + thermo.columns.len().saturating_sub(1);
        println!("{}", header);
        println!("{}", "-".repeat(total_width));
    }
}

/// Report for `count` atoms removed up to `step`.
fn removal_message(count: u64, step: usize) -> String {
    let (atoms, were) = if count == 1 {
        ("atom", "was")
    } else {
        ("atoms", "were")
    };
    format!(
        "soil: {count} {atoms} left the box through a fixed face up to step {step} and {were} \
         removed; later ones are not reported"
    )
}

/// Reduce simulation metrics across ranks and print a thermo row on rank 0.
///
/// The first row after an atom was removed at a fixed face is preceded by one message.
#[allow(clippy::too_many_arguments)]
pub fn print_thermo(
    mut atoms: ResMut<Atom>,
    run_state: Res<RunState>,
    comm: Res<CommResource>,
    neighbor: Res<Neighbor>,
    groups: Option<Res<GroupRegistry>>,
    mut thermo: ResMut<Thermo>,
    mut removal_reported: Local<bool>,
) {
    let step = run_state.total_cycle;
    if thermo.interval == 0 || !step.is_multiple_of(thermo.interval) {
        return;
    }

    // All ranks must participate in collectives before rank 0 formats output.
    let local_ke_all = compute_ke(&atoms, None);
    let global_ke_all = comm.all_reduce_sum_f64(local_ke_all);
    let global_atoms_all = comm.all_reduce_sum_f64(atoms.nlocal() as f64);
    atoms.set_global_natoms(global_atoms_all as u64);
    let local_neighbors = neighbor.neighbor_indices.len() as f64;
    let global_neighbors = comm.all_reduce_sum_f64(local_neighbors);

    if !*removal_reported {
        let removed = comm.all_reduce_sum_f64(atoms.removed_at_fixed_faces() as f64) as u64;
        // The total is the same on every rank, so all of them stop reducing it together.
        *removal_reported = removed > 0;
        if removed > 0 && comm.rank() == 0 {
            eprintln!("{}", removal_message(removed, step));
        }
    }

    let mut group_ke: HashMap<String, f64> = HashMap::new();
    let mut group_count: HashMap<String, f64> = HashMap::new();
    for col in thermo.columns.iter() {
        if let Some(ref gname) = col.group_name {
            if group_ke.contains_key(gname) {
                continue;
            }
            if let Some(group) = groups.as_ref().and_then(|groups| groups.get(gname)) {
                let local_ke = compute_ke(&atoms, Some(&group.mask));
                let local_count = group.count as f64;
                group_ke.insert(gname.clone(), comm.all_reduce_sum_f64(local_ke));
                group_count.insert(gname.clone(), comm.all_reduce_sum_f64(local_count));
            }
        }
    }

    if comm.rank() == 0 {
        let elapsed = thermo.start_time.elapsed().as_secs_f64();
        let steps_since = step.saturating_sub(thermo.last_printed_step) as f64;
        let steps_per_sec = if elapsed > 1e-9 {
            steps_since / elapsed
        } else {
            0.0
        };

        let mut parts: Vec<String> = Vec::new();
        for col in thermo.columns.iter() {
            let val_str = match col.compute_name.as_str() {
                "step" => format!("{:<width$}", step, width = col.width),
                "atoms" => {
                    if let Some(ref gname) = col.group_name {
                        let n = group_count.get(gname).copied().unwrap_or(0.0) as u64;
                        format!("{:<width$}", n, width = col.width)
                    } else {
                        format!("{:<width$}", atoms.natoms(), width = col.width)
                    }
                }
                "ke" => {
                    let ke = if let Some(ref gname) = col.group_name {
                        group_ke.get(gname).copied().unwrap_or(0.0)
                    } else {
                        global_ke_all
                    };
                    format!("{:<width$.6e}", ke, width = col.width)
                }
                "temp" => {
                    let (ke, n) = if let Some(ref gname) = col.group_name {
                        (
                            group_ke.get(gname).copied().unwrap_or(0.0),
                            group_count.get(gname).copied().unwrap_or(0.0),
                        )
                    } else {
                        (global_ke_all, global_atoms_all)
                    };
                    let ndof = 3.0 * n - 3.0;
                    let temp = if ndof > 0.0 { 2.0 * ke / ndof } else { 0.0 };
                    format!("{:<width$.6}", temp, width = col.width)
                }
                "neighbors" if neighbor.has_pair_list() => {
                    format!("{:<width$}", global_neighbors as usize, width = col.width)
                }
                "walltime" => {
                    format!("{:<width$.4}", elapsed, width = col.width)
                }
                "stepps" => {
                    format!("{:<width$.1}", steps_per_sec, width = col.width)
                }
                other => {
                    if let Some(&v) = thermo.values.get(other) {
                        format!("{:<width$.6e}", v, width = col.width)
                    } else {
                        format!("{:<width$}", "N/A", width = col.width)
                    }
                }
            };
            parts.push(val_str);
        }
        println!("{}", parts.join(" "));
        thermo.start_time = Instant::now();
        thermo.last_printed_step = step;
    }
}

/// Reduce virial stress components across ranks and publish them as `virial_*` thermo values.
pub fn output_virial_to_thermo(
    virial: Option<Res<VirialStress>>,
    run_state: Res<RunState>,
    comm: Res<CommResource>,
    mut thermo: ResMut<Thermo>,
) {
    if thermo.interval == 0 || !run_state.total_cycle.is_multiple_of(thermo.interval) {
        return;
    }
    let Some(virial) = virial else {
        return;
    };
    let xx = comm.all_reduce_sum_f64(virial.xx);
    let yy = comm.all_reduce_sum_f64(virial.yy);
    let zz = comm.all_reduce_sum_f64(virial.zz);
    let xy = comm.all_reduce_sum_f64(virial.xy);
    let xz = comm.all_reduce_sum_f64(virial.xz);
    let yz = comm.all_reduce_sum_f64(virial.yz);
    thermo.set("virial_xx", xx);
    thermo.set("virial_yy", yy);
    thermo.set("virial_zz", zz);
    thermo.set("virial_xy", xy);
    thermo.set("virial_xz", xz);
    thermo.set("virial_yz", yz);
}
