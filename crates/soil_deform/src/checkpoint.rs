//! State of a deformation in a checkpoint.

use soil_core::{AtomDataRegistry, Domain};

use super::{AxisDeform, DeformState, DeformStyle, ShearHistory};

const NAME: &str = "deform";

/// Everything that decides how a stage deforms the box.
fn definition(state: &DeformState) -> Vec<f64> {
    let mut values = vec![f64::from(u8::from(state.remap))];
    values.extend(option(state.shear_xy_rate));
    for axis in &state.axes {
        values.extend(match axis.as_ref().map(|axis| &axis.style) {
            None => [0.0; 3],
            Some(DeformStyle::Erate { rate }) => [1.0, *rate, 0.0],
            Some(DeformStyle::Vel { velocity }) => [2.0, *velocity, 0.0],
            Some(&DeformStyle::Final {
                target_lo,
                target_hi,
            }) => [3.0, target_lo, target_hi],
        });
    }
    values
}

/// JSON has no NaN, so a flag comes first.
fn option(value: Option<f64>) -> [f64; 2] {
    value.map_or([0.0; 2], |value| [1.0, value])
}

/// Sets what the next checkpoint holds.
pub(super) fn save(
    registry: &AtomDataRegistry,
    state: &DeformState,
    shear: &ShearHistory,
    domain: &Domain,
) {
    let start = |axis: &Option<AxisDeform>| axis.as_ref().map_or([0.0; 2], |a| [a.lo_0, a.hi_0]);
    let [low, high] = shear.config_box.unwrap_or_default();
    let mut values = vec![state.step as f64];
    values.extend(shear.stage);
    values.extend(option(shear.last_rate));
    values.extend(option(shear.tilt_at_start));
    values.push(domain.tilt[0]);
    for bounds in [low, high, domain.boundaries_low, domain.boundaries_high] {
        values.extend(bounds);
    }
    values.extend(state.axes.iter().flat_map(start));
    values.extend(definition(state));
    registry.save_values(NAME, &values);
}

/// Continues from a loaded checkpoint before the first step of a run, and says how.
///
/// The first stage continues the interrupted one if both deform the same box in the same way with
/// the same timestep, and otherwise starts from the box and shear of the checkpoint.
pub(super) fn resume(
    registry: &AtomDataRegistry,
    state: &mut DeformState,
    shear: &mut ShearHistory,
    domain: &mut Domain,
    dt: f64,
    length: usize,
) -> Option<String> {
    let loaded = registry.loaded_values()?;
    assert!(
        !loaded.is_empty() || state.shear_xy_rate.is_none(),
        "the restart file does not say whether a Lees-Edwards shear had begun, because an older \
         version of SOIL wrote it. If one had begun, the run cannot be resumed; repeat it with this \
         version. If none had begun, put a stage without `deform` before the shear, for example \
         with steps = 1."
    );
    let saved = loaded.get(NAME)?;
    shear.deformed = true;
    let mut rest = saved.iter().copied();
    let mut next = || rest.next().expect("a complete record of the deformation");
    let step = next();
    let stage = [next(), next()];
    let [last_rate, tilt_at_start] = [(); 2].map(|()| (next() != 0.0, next()));
    let tilt = next();
    let [config_low, config_high, low, high] = [(); 4].map(|()| [(); 3].map(|()| next()));
    let starts = [(); 3].map(|()| [next(), next()]);

    // A box that the config has changed since then stays as it is there.
    for d in 0..3 {
        let config = [domain.boundaries_low[d], domain.boundaries_high[d]];
        if config == [config_low[d], config_high[d]] && [low[d], high[d]] != config {
            set_bounds(domain, d, [low[d], high[d]]);
        }
    }
    if last_rate.0 {
        shear.last_rate = Some(last_rate.1);
        shear.tilt_at_start = Some(tilt);
        domain.tilt[0] = tilt;
        domain.triclinic = true;
    }
    let ramp = |axis: &AxisDeform| matches!(axis.style, DeformStyle::Final { .. });
    let whole = step + length as f64 == stage[1];
    // The steps done so far would count as steps in the changed box, also for a shear.
    let same_box = (domain.boundaries_low, domain.boundaries_high) == (low, high);
    let same = same_box
        && definition(state).into_iter().eq(rest)
        && dt == stage[0]
        && step < stage[1]
        && (whole || !state.axes.iter().flatten().any(ramp));
    for (d, axis) in state.axes.iter_mut().enumerate() {
        if let Some(axis) = axis {
            [axis.lo_0, axis.hi_0] = if same {
                starts[d]
            } else {
                [domain.boundaries_low[d], domain.boundaries_high[d]]
            };
        }
    }
    if same {
        state.step = step as usize;
        // `steps` may now ask for more than the interrupted stage had left.
        shear.stage = [stage[0], stage[1].max(step + length as f64)];
        shear.tilt_at_start = tilt_at_start.0.then_some(tilt_at_start.1);
    }
    domain.update_derived();
    domain.bounds_changed = true;
    let how = if same {
        let [_, steps] = shear.stage;
        format!("continues the interrupted stage at step {step} of {steps}")
    } else if state.shear_xy_rate.is_some() || state.axes.iter().any(Option::is_some) {
        "starts the stage anew".to_string()
    } else {
        "the first stage does not deform the box".to_string()
    };
    let (low, high) = (domain.boundaries_low, domain.boundaries_high);
    Some(format!(
        "Deform: {how}, with the box {low:?} to {high:?} and the tilt {}",
        domain.tilt[0]
    ))
}

/// Moves the faces of axis `d`. Deformation runs on one rank only, which owns the whole box.
fn set_bounds(domain: &mut Domain, d: usize, [low, high]: [f64; 2]) {
    domain.boundaries_low[d] = low;
    domain.boundaries_high[d] = high;
    domain.sub_domain_low[d] = low;
    domain.sub_domain_high[d] = high;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The message of a run that is resumed after `step` of 100 steps of a shear.
    fn message(step: usize, rate: f64, steps: usize) -> String {
        let registry = AtomDataRegistry::new();
        let mut domain = Domain::new();
        domain.boundaries_high = [2.0; 3];
        domain.tilt[0] = 0.5;
        let state = |rate, step| DeformState {
            axes: [None, None, None],
            shear_xy_rate: Some(rate),
            shear_initialized: false,
            shear_added: 0.0,
            remap: true,
            step,
            initialized: true,
        };
        let bounds = [domain.boundaries_low, domain.boundaries_high];
        let shear = ShearHistory {
            config_box: Some(bounds),
            stage: [0.1, 100.0],
            ..ShearHistory::default()
        };
        save(&registry, &state(1.0, step), &shear, &domain);
        registry.set_loaded_values(registry.saved_values());
        let (mut state, mut shear) = (state(rate, 0), ShearHistory::default());
        resume(&registry, &mut state, &mut shear, &mut domain, 0.1, steps).unwrap()
    }

    #[test]
    fn a_resumed_run_says_how_it_goes_on() {
        let end = ", with the box [0.0, 0.0, 0.0] to [2.0, 2.0, 2.0] and the tilt 0.5";
        let at = |at: &str| format!("Deform: continues the interrupted stage at step {at}{end}");
        assert_eq!(message(30, 1.0, 70), at("30 of 100"));
        assert_eq!(message(30, 1.0, 20), at("30 of 100"));
        assert_eq!(message(30, 1.0, 90), at("30 of 120"));
        let anew = format!("Deform: starts the stage anew{end}");
        assert_eq!(message(30, 2.0, 70), anew);
        assert_eq!(message(100, 1.0, 70), anew);
    }
}
