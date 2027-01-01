//! Box deformation fix (`[deform]`) for SOIL.
//!
//! Supports per-axis center-symmetric `erate` (`L0 * (1 + rate * dt * step)`),
//! `vel` (`L0 + velocity * dt * step`), and `final` (linear ramp over the stage),
//! plus periodic Lees–Edwards `xy` simple shear (`xy = { style = "erate", rate = γ̇ }`).
//!
//! Re-reads `[deform]` at [`ScheduleSetupSet::PostSetup`] each `[[run]]` stage (snapshotting
//! `lo_0`/`hi_0`, resetting `step`, and clearing axes if omitted) and updates bounds at
//! [`ParticleSimScheduleSet::PreInitialIntegration`].

#![warn(missing_docs)]

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;
use soil_core::Neighbor;
use soil_core::{
    stage_tables, Atom, AtomDataRegistry, CommResource, Config, Domain, ParticleSimScheduleSet,
    Real, ScheduleSetupSet, StageOverrides,
};
use std::fmt;

mod checkpoint;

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

fn default_true() -> bool {
    true
}

const AXIS_NAMES: [&str; 3] = ["x", "y", "z"];

/// Per-axis `[deform]` TOML entry (`erate`, `vel`, or `final`).
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct AxisDeformDef {
    /// Deformation style: `"erate"`, `"vel"`, or `"final"`.
    pub style: String,
    /// Engineering strain rate (required for `"erate"`).
    #[serde(default)]
    pub rate: Option<f64>,
    /// Box-face velocity (required for `"vel"`).
    #[serde(default)]
    pub velocity: Option<f64>,
    /// Target lower bound (required for `"final"`).
    #[serde(default)]
    pub lo: Option<f64>,
    /// Target upper bound (required for `"final"`).
    #[serde(default)]
    pub hi: Option<f64>,
}

/// Top-level `[deform]` TOML configuration section.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(deny_unknown_fields)]
pub struct DeformConfig {
    /// X-axis deformation definition.
    #[serde(default)]
    pub x: Option<AxisDeformDef>,
    /// Y-axis deformation definition.
    #[serde(default)]
    pub y: Option<AxisDeformDef>,
    /// Z-axis deformation definition.
    #[serde(default)]
    pub z: Option<AxisDeformDef>,
    /// Lees–Edwards `xy` simple shear definition (`style = "erate"`, requires periodic x and y).
    #[serde(default)]
    pub xy: Option<AxisDeformDef>,
    /// Whether to affinely remap local atom positions when box bounds change (default: `true`).
    #[serde(default = "default_true")]
    pub remap: bool,
}

/// Runtime deformation mode for a single axis.
#[derive(Clone, Debug)]
pub enum DeformStyle {
    /// Engineering strain rate: `L(t) = L0 * (1 + rate * dt * step)`.
    Erate {
        /// Engineering strain rate (1 / time).
        rate: f64,
    },
    /// Constant face velocity: `L(t) = L0 + velocity * dt * step`.
    Vel {
        /// Combined face velocity (length / time).
        velocity: f64,
    },
    /// Linear ramp to target bounds over the stage's total steps.
    Final {
        /// Target lower bound at the end of the stage.
        target_lo: f64,
        /// Target upper bound at the end of the stage.
        target_hi: f64,
    },
}

/// Validation error for malformed `[deform]` configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeformConfigError {
    message: String,
}

impl DeformConfigError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for DeformConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for DeformConfigError {}

/// Per-axis runtime deformation state.
#[derive(Clone, Debug)]
pub struct AxisDeform {
    /// Deformation style for this axis.
    pub style: DeformStyle,
    /// Stage-start lower bound.
    pub lo_0: f64,
    /// Stage-start upper bound.
    pub hi_0: f64,
}

/// Resource tracking active box deformation and Lees–Edwards shear state.
pub struct DeformState {
    /// Per-axis deformation (`0=x`, `1=y`, `2=z`).
    pub axes: [Option<AxisDeform>; 3],
    /// Lees–Edwards `xy` shear-strain rate `γ̇` (`None` if disabled).
    pub shear_xy_rate: Option<f64>,
    /// Whether the initial streaming profile `v_x = γ̇·(y - y_center)` has been applied.
    pub shear_initialized: bool,
    /// Velocity gradient `dv_x/dy` that this step added to the atoms, for bodies made of atoms.
    pub shear_added: f64,
    /// Whether atom positions are affinely remapped on box changes.
    pub remap: bool,
    /// Elapsed timesteps in the current stage.
    pub step: usize,
    /// Whether `lo_0`/`hi_0` have been snapshotted for the current stage.
    pub initialized: bool,
}

impl DeformState {
    /// Returns `true` if any axis or `xy` shear is active.
    pub fn has_any(&self) -> bool {
        self.axes.iter().any(|a| a.is_some()) || self.shear_xy_rate.is_some()
    }
}

#[derive(Default)]
struct ShearHistory {
    /// Apply only the difference from the last shear rate, even after stages without shear.
    last_rate: Option<f64>,
    tilt_at_start: Option<f64>,
    /// Lower and upper bounds that the config gives the box.
    config_box: Option<[[f64; 3]; 2]>,
    /// Timestep and number of steps of the current stage.
    stage: [f64; 2],
    /// Whether the checkpoint of a resumed run has been considered.
    resumed: bool,
    /// Whether the box has been deformed, also before a restart.
    deformed: bool,
}

/// Plugin registering `[deform]` box deformation and Lees–Edwards shear systems.
pub struct DeformPlugin;

impl Plugin for DeformPlugin {
    fn default_config(&self) -> Option<&str> {
        Some(
            r#"# [deform]
# Per-axis box deformation (compression, expansion, strain control)
# z = { style = "erate", rate = -0.001 }    # engineering strain rate
# x = { style = "vel", velocity = 0.01 }    # constant velocity
# y = { style = "final", lo = 0.0, hi = 0.02 }  # ramp to target
# remap = true  # remap atom positions (default: true)"#,
        )
    }

    fn build(&self, app: &mut App) {
        Config::load::<DeformConfig>(app, "deform");
        install_deform(app);
    }

    fn try_build(&self, app: &mut App) -> Result<(), AppError> {
        if let Some(config) = app.get_resource_ref::<Config>() {
            let domain = config
                .try_section::<soil_core::DomainConfig>("domain")
                .map_err(|e| AppError::message(format!("failed to parse [domain] section: {e}")))?;
            let domain =
                soil_core::decompose_domain(&domain, &soil_core::SingleProcessComm::default());
            let ranks = app
                .get_resource_ref::<CommResource>()
                .map_or(1, |comm| comm.size());
            for table in stage_tables(&config).map_err(|e| AppError::message(e.to_string()))? {
                let config = Config::from_table(table)
                    .try_section::<DeformConfig>("deform")
                    .map_err(|e| {
                        AppError::message(format!("failed to parse [deform] section: {e}"))
                    })?;
                validate_deform_config(&config, &domain, ranks)
                    .map_err(|e| AppError::message(e.to_string()))?;
            }
        }
        Config::try_load::<DeformConfig>(app, "deform")
            .map_err(|e| AppError::message(e.to_string()))?;

        install_deform(app);
        Ok(())
    }
}

fn install_deform(app: &mut App) {
    let state = DeformState {
        axes: [None, None, None],
        shear_xy_rate: None,
        shear_initialized: false,
        shear_added: 0.0,
        remap: true,
        step: 0,
        initialized: false,
    };

    app.add_resource(state)
        .add_resource(ShearHistory::default())
        .add_setup_system(setup_deform, ScheduleSetupSet::PostSetup)
        .add_update_system(apply_deform, ParticleSimScheduleSet::PreInitialIntegration);
}

fn parse_axis_def(
    def: &Option<AxisDeformDef>,
    axis_name: &str,
) -> Result<Option<AxisDeform>, DeformConfigError> {
    let Some(def) = def.as_ref() else {
        return Ok(None);
    };
    let style = match def.style.as_str() {
        "erate" => {
            let rate = def.rate.ok_or_else(|| {
                DeformConfigError::new(format!(
                    "[deform] {axis_name}: style 'erate' requires a 'rate' field"
                ))
            })?;
            DeformStyle::Erate { rate }
        }
        "vel" => {
            let velocity = def.velocity.ok_or_else(|| {
                DeformConfigError::new(format!(
                    "[deform] {axis_name}: style 'vel' requires a 'velocity' field"
                ))
            })?;
            DeformStyle::Vel { velocity }
        }
        "final" => {
            let lo = def.lo.ok_or_else(|| {
                DeformConfigError::new(format!(
                    "[deform] {axis_name}: style 'final' requires a 'lo' field"
                ))
            })?;
            let hi = def.hi.ok_or_else(|| {
                DeformConfigError::new(format!(
                    "[deform] {axis_name}: style 'final' requires a 'hi' field"
                ))
            })?;
            DeformStyle::Final {
                target_lo: lo,
                target_hi: hi,
            }
        }
        other => {
            return Err(DeformConfigError::new(format!(
                "[deform] {axis_name}: unknown style '{other}'. Use 'erate', 'vel', or 'final'."
            )));
        }
    };

    Ok(Some(AxisDeform {
        style,
        lo_0: 0.0,
        hi_0: 0.0,
    }))
}

fn parse_shear_rate(def: &Option<AxisDeformDef>) -> Result<Option<f64>, DeformConfigError> {
    let Some(def) = def.as_ref() else {
        return Ok(None);
    };
    match def.style.as_str() {
        "erate" => {
            let rate = def.rate.ok_or_else(|| {
                DeformConfigError::new(
                    "[deform] xy: style 'erate' requires a 'rate' field (shear-strain rate)",
                )
            })?;
            Ok(Some(rate))
        }
        other => Err(DeformConfigError::new(format!(
            "[deform] xy: unsupported style '{other}'. Lees-Edwards shear only supports style 'erate'."
        ))),
    }
}

fn validate_deform_config(
    config: &DeformConfig,
    domain: &Domain,
    mpi_ranks: i32,
) -> Result<([Option<AxisDeform>; 3], Option<f64>), DeformConfigError> {
    let axes = [
        parse_axis_def(&config.x, "x")?,
        parse_axis_def(&config.y, "y")?,
        parse_axis_def(&config.z, "z")?,
    ];
    let shear_xy_rate = parse_shear_rate(&config.xy)?;
    let has_active_deform = axes.iter().any(|axis| axis.is_some()) || shear_xy_rate.is_some();

    if has_active_deform && mpi_ranks > 1 {
        return Err(DeformConfigError::new(format!(
            "soil_deform does not support active [deform] with MPI rank count {mpi_ranks}: deformation currently performs an unsupported subdomain-bound update by setting each rank's sub_domain_low/sub_domain_high to the global box. Run with one MPI rank or disable [deform] until MPI subdomain deformation is implemented."
        )));
    }

    if shear_xy_rate.is_some() && (!domain.is_periodic(0) || !domain.is_periodic(1)) {
        return Err(DeformConfigError::new(format!(
            "[deform] xy shear requires periodic x and y boundaries; got x={:?}, y={:?}",
            domain.boundary_type[0], domain.boundary_type[1]
        )));
    }

    Ok((axes, shear_xy_rate))
}

fn next_axis_bounds(
    axis: &AxisDeform,
    axis_name: &str,
    dt: f64,
    step: usize,
    total_steps: usize,
) -> Result<(f64, f64), DeformConfigError> {
    let lo_0 = axis.lo_0;
    let hi_0 = axis.hi_0;
    let l0 = hi_0 - lo_0;

    let (new_lo, new_hi) = match &axis.style {
        DeformStyle::Erate { rate } => {
            let new_l = l0 * (1.0 + rate * dt * step as f64);
            let center = (lo_0 + hi_0) * 0.5;
            (center - new_l * 0.5, center + new_l * 0.5)
        }
        DeformStyle::Vel { velocity } => {
            let new_l = l0 + velocity * dt * step as f64;
            let center = (lo_0 + hi_0) * 0.5;
            (center - new_l * 0.5, center + new_l * 0.5)
        }
        DeformStyle::Final {
            target_lo,
            target_hi,
        } => {
            let frac = if total_steps > 0 {
                ((step as f64) / (total_steps as f64)).min(1.0)
            } else {
                1.0
            };
            (
                lo_0 + (target_lo - lo_0) * frac,
                hi_0 + (target_hi - hi_0) * frac,
            )
        }
    };

    if new_hi - new_lo <= 0.0 {
        return Err(DeformConfigError::new(format!(
            "[deform] {axis_name}: box would collapse at step {step} (lo={new_lo}, hi={new_hi}); reduce compression rate/velocity or choose final bounds with hi > lo"
        )));
    }

    Ok((new_lo, new_hi))
}

fn needs_stage_total_steps(state: &DeformState) -> bool {
    state
        .axes
        .iter()
        .flatten()
        .any(|axis| matches!(axis.style, DeformStyle::Final { .. }))
}

fn current_stage_total_steps(
    run_state: Option<&soil_core::RunState>,
    scheduler_manager: Option<&SchedulerManager>,
) -> Result<usize, DeformConfigError> {
    let run_state = run_state.ok_or_else(|| {
        DeformConfigError::new(
            "[deform] final style requires RunState to determine the current stage's total steps; add RunPlugin before DeformPlugin",
        )
    })?;
    let scheduler_manager = scheduler_manager.ok_or_else(|| {
        DeformConfigError::new(
            "[deform] final style requires SchedulerManager to determine the current run stage; use the grass scheduler/RunPlugin",
        )
    })?;
    let stage_idx = scheduler_manager.index;

    let count_len = run_state.cycle_count.len();
    let total_len = run_state.cycle_remaining.len();
    if stage_idx >= count_len || stage_idx >= total_len {
        return Err(DeformConfigError::new(format!(
            "[deform] final style cannot determine total steps for current stage {stage_idx}: RunState has cycle_count len {count_len} and cycle_remaining len {total_len}; ensure RunPlugin initialized this stage before deformation"
        )));
    }

    Ok(run_state.cycle_remaining[stage_idx] as usize)
}

fn setup_deform(
    mut state: ResMut<DeformState>,
    mut domain: ResMut<Domain>,
    mut shear: ResMut<ShearHistory>,
    comm: Res<CommResource>,
    stage_overrides: Res<StageOverrides>,
) {
    let config: DeformConfig = stage_overrides.section("deform");
    let (axes, shear_xy_rate) = validate_deform_config(&config, &domain, comm.size())
        .expect("DeformPlugin validated every declared stage before the scheduler started");
    let bounds = [domain.boundaries_low, domain.boundaries_high];
    shear.config_box.get_or_insert(bounds);
    if state.initialized {
        shear.tilt_at_start = Some(domain.tilt[0]);
        if shear_xy_rate.is_none() {
            domain.boundary_vel[0] = 0.0;
        }
    }
    state.axes = axes;
    state.shear_xy_rate = shear_xy_rate;
    state.shear_initialized = false;
    state.remap = config.remap;

    for (dim, axis) in state.axes.iter_mut().enumerate() {
        if let Some(ax) = axis {
            ax.lo_0 = domain.boundaries_low[dim];
            ax.hi_0 = domain.boundaries_high[dim];
        }
    }
    state.initialized = true;
    state.step = 0;
    shear.stage = [0.0; 2];

    if comm.rank() == 0 && state.has_any() {
        for (dim, axis) in state.axes.iter().enumerate() {
            if let Some(ax) = axis {
                let range = ax.hi_0 - ax.lo_0;
                match &ax.style {
                    DeformStyle::Erate { rate } => {
                        println!(
                            "Deform {}: erate rate={:.6e}, L0={:.6e} [{:.6e}, {:.6e}]",
                            AXIS_NAMES[dim], rate, range, ax.lo_0, ax.hi_0
                        );
                    }
                    DeformStyle::Vel { velocity } => {
                        println!(
                            "Deform {}: vel velocity={:.6e}, L0={:.6e} [{:.6e}, {:.6e}]",
                            AXIS_NAMES[dim], velocity, range, ax.lo_0, ax.hi_0
                        );
                    }
                    DeformStyle::Final {
                        target_lo,
                        target_hi,
                    } => {
                        println!(
                            "Deform {}: final [{:.6e}, {:.6e}] -> [{:.6e}, {:.6e}]",
                            AXIS_NAMES[dim], ax.lo_0, ax.hi_0, target_lo, target_hi
                        );
                    }
                }
            }
        }
        if let Some(rate) = state.shear_xy_rate {
            let ly = domain.boundaries_high[1] - domain.boundaries_low[1];
            println!(
                "Deform xy: Lees-Edwards shear erate={:.6e} (γ̇), Δv=γ̇·Ly={:.6e}",
                rate,
                rate * ly
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_deform(
    mut atoms: ResMut<Atom>,
    mut domain: ResMut<Domain>,
    mut state: ResMut<DeformState>,
    mut shear: ResMut<ShearHistory>,
    mut neighbor: ResMut<Neighbor>,
    run_state: Option<Res<soil_core::RunState>>,
    scheduler_manager: Option<Res<SchedulerManager>>,
    registry: Option<Res<AtomDataRegistry>>,
) {
    let dt = atoms.dt;
    let length = current_stage_total_steps(run_state.as_deref(), scheduler_manager.as_deref());
    if let (false, Some(registry)) = (shear.resumed, &registry) {
        let length = *length.as_ref().unwrap_or(&0);
        let resumed = checkpoint::resume(registry, &mut state, &mut shear, &mut domain, dt, length);
        if let Some(message) = resumed {
            neighbor.last_build_pos.clear();
            // Printed once, since only runs on one rank deform the box.
            println!("{message}");
        }
    }
    shear.resumed = true;
    state.shear_added = 0.0;
    shear.deformed |= state.has_any();
    if !state.initialized || !state.has_any() {
        // A run that is killed in a pause must also keep what came before.
        if let (true, Some(registry)) = (shear.deformed, &registry) {
            checkpoint::save(registry, &state, &shear, &domain);
        }
        return;
    }

    state.step += 1;
    let step = state.step;
    let nlocal = atoms.nlocal() as usize;
    let atoms = &mut *atoms;

    let total_steps = if shear.stage[1] > 0.0 {
        shear.stage[1] as usize
    } else if needs_stage_total_steps(&state) {
        length.expect("DeformPlugin validated the declared run stages before the scheduler started")
    } else {
        length.unwrap_or(0)
    };
    shear.stage = [dt, total_steps as f64];

    let mut box_changed = false;

    for (dim, axis) in state.axes.iter().enumerate() {
        let Some(axis) = axis else {
            continue;
        };

        let old_lo = domain.boundaries_low[dim];
        let old_hi = domain.boundaries_high[dim];
        let old_size = old_hi - old_lo;

        let (new_lo, new_hi) = next_axis_bounds(axis, AXIS_NAMES[dim], dt, step, total_steps)
            .expect(
                "DeformPlugin validated declared deformation bounds before the scheduler started",
            );

        let new_size = new_hi - new_lo;

        if state.remap && old_size > 0.0 {
            let scale = new_size / old_size;
            let new_center = (new_lo + new_hi) * 0.5;
            let old_center = (old_lo + old_hi) * 0.5;

            for pos in atoms.pos.iter_mut().take(nlocal) {
                pos[dim] = (new_center + (real_to_f64(pos[dim]) - old_center) * scale) as Real;
            }
        }

        domain.boundaries_low[dim] = new_lo;
        domain.boundaries_high[dim] = new_hi;
        domain.size[dim] = new_size;
        domain.sub_domain_low[dim] = new_lo;
        domain.sub_domain_high[dim] = new_hi;
        domain.sub_length[dim] = new_size;

        box_changed = true;
    }

    if let Some(rate) = state.shear_xy_rate {
        let lx = domain.size[0];
        let ly = domain.size[1];
        let dv = rate * ly;

        if !state.shear_initialized {
            if shear.last_rate != Some(rate) {
                let delta = shear.last_rate.map_or(rate, |last| rate - last);
                let yc = 0.5 * (domain.boundaries_low[1] + domain.boundaries_high[1]);
                for (pos, vel) in atoms.pos.iter().zip(atoms.vel.iter_mut()).take(nlocal) {
                    vel[0] += (delta * (real_to_f64(pos[1]) - yc)) as Real;
                }
                shear.last_rate = Some(rate);
                state.shear_added = delta;
            }
            state.shear_initialized = true;
        }

        // Box-flip wrap into [-Lx/2, Lx/2] keeps the ghost/stencil reach bounded.
        let shift = rate * dt * step as f64 * ly;
        let raw = shear.tilt_at_start.map_or(shift, |tilt| tilt + shift);
        domain.tilt[0] = raw - lx * (raw / lx).round();
        domain.boundary_vel[0] = dv;
        domain.triclinic = true;
        box_changed = true;
    }

    if box_changed {
        domain.volume = domain.size[0] * domain.size[1] * domain.size[2];
        // Trigger `recompute_bins` in `sort_atoms_by_bin`; a stale bin grid under
        // box expansion or tilt changes can run past `bin_total_cells`.
        domain.bounds_changed = true;
        neighbor.last_build_pos.clear();
    }
    if let Some(registry) = registry {
        checkpoint::save(&registry, &state, &shear, &domain);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use grass_app::App;
    use soil_core::BoundaryType;
    use soil_core::RunState;

    fn make_atoms_at(positions: &[[f64; 3]], radius: f64) -> Atom {
        let mut atom = Atom::new();
        for (i, &pos) in positions.iter().enumerate() {
            // SAFETY: Core-only test fixture with no registered AtomData extensions;
            // layout is set immediately below to match the pushed rows.
            unsafe { atom.push_test_atom(i as u32, pos, radius, 1.0) };
        }
        let n = positions.len();
        // SAFETY: Core-only fixture with `n` local rows, 0 ghost rows, and no extensions.
        unsafe { atom.set_layout_unchecked(n as u32, 0, n as u64) };
        atom.dt = 0.001;
        atom
    }

    fn make_atoms(n: usize) -> Atom {
        let positions: Vec<[f64; 3]> = (0..n).map(|i| [i as f64, 0.0, 0.0]).collect();
        make_atoms_at(&positions, 0.5)
    }

    #[test]
    fn malformed_deform_is_returned_by_fallible_plugin_registration() {
        let mut app = App::new();
        app.add_resource(Config::from_str(
            r#"[deform]
x = { style = "erate" }
"#,
        ));

        let error = match app.try_add_plugins(DeformPlugin) {
            Ok(_) => panic!("malformed configuration unexpectedly registered"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("requires a 'rate' field"),
            "unexpected error: {error}"
        );
    }

    fn make_domain(lo: [f64; 3], hi: [f64; 3]) -> Domain {
        let size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let mut d = Domain::new();
        d.boundaries_low = lo;
        d.boundaries_high = hi;
        d.sub_domain_low = lo;
        d.sub_domain_high = hi;
        d.sub_length = size;
        d.size = size;
        d.volume = size[0] * size[1] * size[2];
        d
    }

    fn make_neighbor() -> Neighbor {
        Neighbor::new()
    }

    fn make_run_state(total_steps: u32) -> RunState {
        make_multi_stage_run_state(&[total_steps])
    }

    fn make_multi_stage_run_state(stage_steps: &[u32]) -> RunState {
        let mut rs = RunState::new();
        for &steps in stage_steps {
            rs.cycle_count.push(0);
            rs.cycle_remaining.push(steps);
        }
        rs
    }

    fn make_scheduler_manager(index: usize) -> SchedulerManager {
        let mut scheduler_manager = SchedulerManager::new();
        scheduler_manager.index = index;
        scheduler_manager
    }

    fn make_deform_app(
        atoms: Atom,
        domain: Domain,
        state: DeformState,
        run_state: RunState,
        stage_index: Option<usize>,
    ) -> App {
        let mut app = App::new();
        app.add_resource(atoms);
        app.add_resource(domain);
        app.add_resource(state);
        app.add_resource(ShearHistory::default());
        app.add_resource(make_neighbor());
        app.add_resource(run_state);
        if let Some(idx) = stage_index {
            app.add_resource(make_scheduler_manager(idx));
        }
        app.add_update_system(apply_deform, ParticleSimScheduleSet::PreInitialIntegration);
        app.organize_systems();
        app
    }

    fn shear_app() -> App {
        let mut app = App::new();
        let mut domain = make_domain([0.0; 3], [1.0; 3]);
        domain.boundary_type = [BoundaryType::Periodic; 3];
        app.add_resource(domain)
            .add_resource(make_atoms_at(&[[0.5, 0.9, 0.5], [0.5, 0.25, 0.5]], 0.01))
            .add_resource(make_neighbor())
            .add_resource(CommResource(Box::new(soil_core::SingleProcessComm::new())));
        app.add_resource(StageOverrides {
            table: toml::Table::new(),
        });
        install_deform(&mut app);
        app.organize_systems();
        app
    }

    fn shear_stage(app: &mut App, rate: Option<f64>, steps: usize) -> (Vec<[Real; 3]>, f64, f64) {
        let config = rate.map_or_else(String::new, |rate| {
            format!(r#"deform.xy = {{ style = "erate", rate = {rate:?} }}"#)
        });
        app.add_resource(StageOverrides {
            table: config.parse().unwrap(),
        });
        app.setup();
        for _ in 0..steps {
            app.run();
        }
        let atoms = app.get_resource_ref::<Atom>().unwrap();
        let domain = app.get_resource_ref::<Domain>().unwrap();
        (atoms.vel.to_vec(), domain.tilt[0], domain.boundary_vel[0])
    }

    #[test]
    fn shear_stage_split_matches_continuous_run() {
        let continuous = shear_stage(&mut shear_app(), Some(1.0), 100);
        assert_eq!(continuous.0[0][0], 0.9 as Real - 0.5);
        assert_eq!(continuous.1, 0.1);
        let mut app = shear_app();
        shear_stage(&mut app, Some(1.0), 50);
        assert_eq!(shear_stage(&mut app, Some(1.0), 50), continuous);
    }

    #[test]
    fn shear_stage_pause_stops_only_the_boundary() {
        let mut app = shear_app();
        let (vel, tilt, speed) = shear_stage(&mut app, Some(1.0), 50);
        let paused = shear_stage(&mut app, None, 10);
        let resumed = shear_stage(&mut app, Some(1.0), 50);
        assert_eq!(paused, (vel.clone(), tilt, 0.0));
        assert_eq!(resumed, (vel, 2.0 * tilt, speed));
    }

    #[test]
    fn shear_stage_rate_change_adds_only_the_difference() {
        let mut app = shear_app();
        shear_stage(&mut app, Some(1.0), 50);
        let (vel, tilt, speed) = shear_stage(&mut app, Some(0.5), 100);
        assert_eq!(vel[1][0], -0.125);
        assert_eq!((tilt, speed), (0.1, 0.5));
    }

    #[test]
    fn erate_shrinks_box_symmetrically() {
        let state = DeformState {
            axes: [
                None,
                None,
                Some(AxisDeform {
                    style: DeformStyle::Erate { rate: -1.0 },
                    lo_0: 0.0,
                    hi_0: 1.0,
                }),
            ],
            remap: true,
            shear_xy_rate: None,
            shear_initialized: false,
            shear_added: 0.0,
            step: 0,
            initialized: true,
        };

        let mut app = make_deform_app(
            make_atoms(0),
            make_domain([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            state,
            make_run_state(1000),
            None,
        );
        app.run();

        let d = app.get_resource_ref::<Domain>().unwrap();
        assert!((d.boundaries_low[2] - 0.0005).abs() < 1e-12);
        assert!((d.boundaries_high[2] - 0.9995).abs() < 1e-12);
        assert!((d.size[2] - 0.999).abs() < 1e-12);
        assert!((d.boundaries_low[0]).abs() < 1e-12);
        assert!((d.boundaries_high[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn vel_expands_box() {
        let mut atoms = make_atoms(0);
        atoms.dt = 0.01;
        let state = DeformState {
            axes: [
                Some(AxisDeform {
                    style: DeformStyle::Vel { velocity: 1.0 },
                    lo_0: 0.0,
                    hi_0: 1.0,
                }),
                None,
                None,
            ],
            remap: true,
            shear_xy_rate: None,
            shear_initialized: false,
            shear_added: 0.0,
            step: 0,
            initialized: true,
        };

        let mut app = make_deform_app(
            atoms,
            make_domain([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            state,
            make_run_state(100),
            None,
        );
        app.run();

        let d = app.get_resource_ref::<Domain>().unwrap();
        assert!((d.size[0] - 1.01).abs() < 1e-12);
    }

    #[test]
    fn final_ramps_to_target() {
        let state = DeformState {
            axes: [
                None,
                Some(AxisDeform {
                    style: DeformStyle::Final {
                        target_lo: 0.1,
                        target_hi: 0.9,
                    },
                    lo_0: 0.0,
                    hi_0: 1.0,
                }),
                None,
            ],
            remap: true,
            shear_xy_rate: None,
            shear_initialized: false,
            shear_added: 0.0,
            step: 0,
            initialized: true,
        };

        let mut app = make_deform_app(
            make_atoms(0),
            make_domain([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            state,
            make_run_state(10),
            Some(0),
        );

        for _ in 0..10 {
            app.run();
        }

        let d = app.get_resource_ref::<Domain>().unwrap();
        assert!((d.boundaries_low[1] - 0.1).abs() < 1e-10);
        assert!((d.boundaries_high[1] - 0.9).abs() < 1e-10);
    }

    #[test]
    fn final_uses_current_stage_total_steps_in_multi_stage_run_state() {
        let state = DeformState {
            axes: [
                Some(AxisDeform {
                    style: DeformStyle::Final {
                        target_lo: -0.5,
                        target_hi: 1.5,
                    },
                    lo_0: 0.0,
                    hi_0: 1.0,
                }),
                None,
                None,
            ],
            remap: true,
            shear_xy_rate: None,
            shear_initialized: false,
            shear_added: 0.0,
            step: 0,
            initialized: true,
        };

        let mut app = make_deform_app(
            make_atoms(0),
            make_domain([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            state,
            make_multi_stage_run_state(&[3, 0, 4]),
            Some(2),
        );

        for _ in 0..2 {
            app.run();
        }

        {
            let d = app.get_resource_ref::<Domain>().unwrap();
            assert!((d.boundaries_low[0] - (-0.25)).abs() < 1e-12);
            assert!((d.boundaries_high[0] - 1.25).abs() < 1e-12);
        }

        for _ in 0..2 {
            app.run();
        }

        let d = app.get_resource_ref::<Domain>().unwrap();
        assert!((d.boundaries_low[0] - (-0.5)).abs() < 1e-12);
        assert!((d.boundaries_high[0] - 1.5).abs() < 1e-12);
    }

    #[test]
    fn final_zero_step_stage_uses_zero_total_without_one_step_fallback() {
        let state = DeformState {
            axes: [
                None,
                Some(AxisDeform {
                    style: DeformStyle::Final {
                        target_lo: 0.2,
                        target_hi: 0.8,
                    },
                    lo_0: 0.0,
                    hi_0: 1.0,
                }),
                None,
            ],
            remap: true,
            shear_xy_rate: None,
            shear_initialized: false,
            shear_added: 0.0,
            step: 0,
            initialized: true,
        };

        let mut app = make_deform_app(
            make_atoms(0),
            make_domain([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            state,
            make_multi_stage_run_state(&[5, 0]),
            Some(1),
        );
        app.run();

        let d = app.get_resource_ref::<Domain>().unwrap();
        assert!((d.boundaries_low[1] - 0.2).abs() < 1e-12);
        assert!((d.boundaries_high[1] - 0.8).abs() < 1e-12);
    }

    #[test]
    fn final_missing_run_state_reports_validation_error() {
        let scheduler_manager = make_scheduler_manager(0);
        let err = current_stage_total_steps(None, Some(&scheduler_manager)).unwrap_err();
        assert_eq!(
            err.to_string(),
            "[deform] final style requires RunState to determine the current stage's total steps; add RunPlugin before DeformPlugin"
        );
    }

    #[test]
    fn final_stale_run_state_stage_index_reports_validation_error() {
        let run_state = make_run_state(4);
        let scheduler_manager = make_scheduler_manager(1);
        let err =
            current_stage_total_steps(Some(&run_state), Some(&scheduler_manager)).unwrap_err();
        assert_eq!(
            err.to_string(),
            "[deform] final style cannot determine total steps for current stage 1: RunState has cycle_count len 1 and cycle_remaining len 1; ensure RunPlugin initialized this stage before deformation"
        );
    }

    #[test]
    fn remap_scales_atom_positions() {
        let atoms = make_atoms_at(&[[0.5, 0.5, 0.5], [0.75, 0.5, 0.75]], 0.1);
        let state = DeformState {
            axes: [
                None,
                None,
                Some(AxisDeform {
                    style: DeformStyle::Erate { rate: -1.0 },
                    lo_0: 0.0,
                    hi_0: 1.0,
                }),
            ],
            remap: true,
            shear_xy_rate: None,
            shear_initialized: false,
            shear_added: 0.0,
            step: 0,
            initialized: true,
        };

        let mut app = make_deform_app(
            atoms,
            make_domain([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            state,
            make_run_state(1000),
            None,
        );
        app.run();

        let a = app.get_resource_ref::<Atom>().unwrap();
        let d = app.get_resource_ref::<Domain>().unwrap();

        let center_z = (d.boundaries_low[2] + d.boundaries_high[2]) * 0.5;
        assert!(
            (real_to_f64(a.pos[0][2]) - center_z).abs() < 1e-12,
            "Center atom should stay at center: {} vs {}",
            a.pos[0][2],
            center_z
        );
        assert!((a.pos[0][0] - 0.5).abs() < 1e-12);
        assert!((a.pos[1][0] - 0.75).abs() < 1e-12);
    }

    #[test]
    fn no_remap_leaves_atoms_in_place() {
        let atoms = make_atoms_at(&[[0.5, 0.5, 0.5]], 0.1);
        let state = DeformState {
            axes: [
                None,
                None,
                Some(AxisDeform {
                    style: DeformStyle::Erate { rate: -1.0 },
                    lo_0: 0.0,
                    hi_0: 1.0,
                }),
            ],
            remap: false,
            shear_xy_rate: None,
            shear_initialized: false,
            shear_added: 0.0,
            step: 0,
            initialized: true,
        };

        let mut app = make_deform_app(
            atoms,
            make_domain([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            state,
            make_run_state(1000),
            None,
        );
        app.run();

        let a = app.get_resource_ref::<Atom>().unwrap();
        assert!((a.pos[0][2] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn multiple_axes_deform_independently() {
        let mut atoms = make_atoms(0);
        atoms.dt = 0.01;
        let state = DeformState {
            axes: [
                Some(AxisDeform {
                    style: DeformStyle::Vel { velocity: 1.0 },
                    lo_0: 0.0,
                    hi_0: 1.0,
                }),
                None,
                Some(AxisDeform {
                    style: DeformStyle::Erate { rate: -0.5 },
                    lo_0: 0.0,
                    hi_0: 1.0,
                }),
            ],
            remap: true,
            shear_xy_rate: None,
            shear_initialized: false,
            shear_added: 0.0,
            step: 0,
            initialized: true,
        };

        let mut app = make_deform_app(
            atoms,
            make_domain([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            state,
            make_run_state(100),
            None,
        );
        app.run();

        let d = app.get_resource_ref::<Domain>().unwrap();
        assert!((d.size[0] - 1.01).abs() < 1e-12);
        assert!((d.size[1] - 1.0).abs() < 1e-12);
        assert!((d.size[2] - 0.995).abs() < 1e-12);
    }

    #[test]
    fn volume_updates_correctly() {
        let state = DeformState {
            axes: [
                None,
                None,
                Some(AxisDeform {
                    style: DeformStyle::Erate { rate: -1.0 },
                    lo_0: 0.0,
                    hi_0: 4.0,
                }),
            ],
            remap: true,
            shear_xy_rate: None,
            shear_initialized: false,
            shear_added: 0.0,
            step: 0,
            initialized: true,
        };

        let mut app = make_deform_app(
            make_atoms(0),
            make_domain([0.0, 0.0, 0.0], [2.0, 3.0, 4.0]),
            state,
            make_run_state(1000),
            None,
        );
        app.run();

        let d = app.get_resource_ref::<Domain>().unwrap();
        let expected_vol = d.size[0] * d.size[1] * d.size[2];
        assert!((d.volume - expected_vol).abs() < 1e-10);
    }

    #[test]
    fn parse_erate_config() {
        let def = AxisDeformDef {
            style: "erate".to_string(),
            rate: Some(-0.001),
            velocity: None,
            lo: None,
            hi: None,
        };
        let axis = parse_axis_def(&Some(def), "z").unwrap().unwrap();
        match axis.style {
            DeformStyle::Erate { rate } => assert!((rate - (-0.001)).abs() < 1e-15),
            _ => panic!("Expected Erate style"),
        }
    }

    #[test]
    fn parse_vel_config() {
        let def = AxisDeformDef {
            style: "vel".to_string(),
            rate: None,
            velocity: Some(0.5),
            lo: None,
            hi: None,
        };
        let axis = parse_axis_def(&Some(def), "x").unwrap().unwrap();
        match axis.style {
            DeformStyle::Vel { velocity } => assert!((velocity - 0.5).abs() < 1e-15),
            _ => panic!("Expected Vel style"),
        }
    }

    #[test]
    fn parse_final_config() {
        let def = AxisDeformDef {
            style: "final".to_string(),
            rate: None,
            velocity: None,
            lo: Some(0.1),
            hi: Some(0.9),
        };
        let axis = parse_axis_def(&Some(def), "y").unwrap().unwrap();
        match axis.style {
            DeformStyle::Final {
                target_lo,
                target_hi,
            } => {
                assert!((target_lo - 0.1).abs() < 1e-15);
                assert!((target_hi - 0.9).abs() < 1e-15);
            }
            _ => panic!("Expected Final style"),
        }
    }

    #[test]
    fn none_axis_returns_none() {
        assert!(parse_axis_def(&None, "x").unwrap().is_none());
    }

    #[test]
    fn erate_missing_rate_reports_validation_error() {
        let def = AxisDeformDef {
            style: "erate".to_string(),
            rate: None,
            velocity: None,
            lo: None,
            hi: None,
        };
        let err = parse_axis_def(&Some(def), "z").unwrap_err();
        assert_eq!(
            err.to_string(),
            "[deform] z: style 'erate' requires a 'rate' field"
        );
    }

    #[test]
    fn vel_missing_velocity_reports_validation_error() {
        let def = AxisDeformDef {
            style: "vel".to_string(),
            rate: None,
            velocity: None,
            lo: None,
            hi: None,
        };
        let err = parse_axis_def(&Some(def), "x").unwrap_err();
        assert_eq!(
            err.to_string(),
            "[deform] x: style 'vel' requires a 'velocity' field"
        );
    }

    #[test]
    fn final_missing_bounds_report_validation_errors() {
        let missing_lo = AxisDeformDef {
            style: "final".to_string(),
            rate: None,
            velocity: None,
            lo: None,
            hi: Some(1.0),
        };
        let err = parse_axis_def(&Some(missing_lo), "y").unwrap_err();
        assert_eq!(
            err.to_string(),
            "[deform] y: style 'final' requires a 'lo' field"
        );

        let missing_hi = AxisDeformDef {
            style: "final".to_string(),
            rate: None,
            velocity: None,
            lo: Some(0.0),
            hi: None,
        };
        let err = parse_axis_def(&Some(missing_hi), "y").unwrap_err();
        assert_eq!(
            err.to_string(),
            "[deform] y: style 'final' requires a 'hi' field"
        );
    }

    #[test]
    fn unknown_axis_style_reports_validation_error() {
        let def = AxisDeformDef {
            style: "wiggle".to_string(),
            rate: None,
            velocity: None,
            lo: None,
            hi: None,
        };
        let err = parse_axis_def(&Some(def), "x").unwrap_err();
        assert_eq!(
            err.to_string(),
            "[deform] x: unknown style 'wiggle'. Use 'erate', 'vel', or 'final'."
        );
    }

    #[test]
    fn xy_unsupported_style_reports_validation_error() {
        let def = AxisDeformDef {
            style: "vel".to_string(),
            rate: None,
            velocity: Some(0.5),
            lo: None,
            hi: None,
        };
        let err = parse_shear_rate(&Some(def)).unwrap_err();
        assert_eq!(
            err.to_string(),
            "[deform] xy: unsupported style 'vel'. Lees-Edwards shear only supports style 'erate'."
        );
    }

    #[test]
    fn xy_erate_missing_rate_reports_validation_error() {
        let def = AxisDeformDef {
            style: "erate".to_string(),
            rate: None,
            velocity: None,
            lo: None,
            hi: None,
        };
        let err = parse_shear_rate(&Some(def)).unwrap_err();
        assert_eq!(
            err.to_string(),
            "[deform] xy: style 'erate' requires a 'rate' field (shear-strain rate)"
        );
    }

    #[test]
    fn xy_non_periodic_boundaries_report_validation_error() {
        let config = DeformConfig {
            xy: Some(AxisDeformDef {
                style: "erate".to_string(),
                rate: Some(0.5),
                velocity: None,
                lo: None,
                hi: None,
            }),
            ..DeformConfig::default()
        };
        let mut domain = make_domain([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        domain.boundary_type = [
            BoundaryType::Periodic,
            BoundaryType::Fixed,
            BoundaryType::Periodic,
        ];

        let err = validate_deform_config(&config, &domain, 1).unwrap_err();
        assert_eq!(
            err.to_string(),
            "[deform] xy shear requires periodic x and y boundaries; got x=Periodic, y=Fixed"
        );
    }

    #[test]
    fn active_deform_with_mpi_reports_subdomain_validation_error() {
        let config = DeformConfig {
            z: Some(AxisDeformDef {
                style: "erate".to_string(),
                rate: Some(-0.001),
                velocity: None,
                lo: None,
                hi: None,
            }),
            ..DeformConfig::default()
        };
        let domain = make_domain([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);

        let err = validate_deform_config(&config, &domain, 2).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("soil_deform"));
        assert!(message.contains("MPI rank count 2"));
        assert!(message.contains("unsupported subdomain-bound update"));
        assert!(message.contains("sub_domain_low/sub_domain_high"));
    }

    #[test]
    fn no_deform_with_mpi_is_accepted() {
        let config = DeformConfig::default();
        let domain = make_domain([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);

        let (axes, shear_xy_rate) = validate_deform_config(&config, &domain, 4).unwrap();
        assert!(axes.iter().all(|axis| axis.is_none()));
        assert!(shear_xy_rate.is_none());
    }

    #[test]
    fn erate_box_collapse_reports_validation_error() {
        let axis = AxisDeform {
            style: DeformStyle::Erate { rate: -1.0 },
            lo_0: 0.0,
            hi_0: 1.0,
        };
        let err = next_axis_bounds(&axis, "z", 1.0, 1, 1).unwrap_err();
        assert_eq!(
            err.to_string(),
            "[deform] z: box would collapse at step 1 (lo=0.5, hi=0.5); reduce compression rate/velocity or choose final bounds with hi > lo"
        );
    }

    #[test]
    fn vel_box_collapse_reports_validation_error() {
        let axis = AxisDeform {
            style: DeformStyle::Vel { velocity: -1.0 },
            lo_0: 0.0,
            hi_0: 1.0,
        };
        let err = next_axis_bounds(&axis, "x", 1.0, 1, 1).unwrap_err();
        assert_eq!(
            err.to_string(),
            "[deform] x: box would collapse at step 1 (lo=0.5, hi=0.5); reduce compression rate/velocity or choose final bounds with hi > lo"
        );
    }

    #[test]
    fn final_box_collapse_reports_validation_error() {
        let axis = AxisDeform {
            style: DeformStyle::Final {
                target_lo: 1.0,
                target_hi: 0.0,
            },
            lo_0: 0.0,
            hi_0: 1.0,
        };
        let err = next_axis_bounds(&axis, "y", 1.0, 1, 1).unwrap_err();
        assert_eq!(
            err.to_string(),
            "[deform] y: box would collapse at step 1 (lo=1, hi=0); reduce compression rate/velocity or choose final bounds with hi > lo"
        );
    }
}
