//! Method-agnostic translational constraints for SOIL (`[[pin]]`).
//!
//! [`SoilFixesPlugin`] captures each pinned atom's initial position lazily on the
//! first populated group mask and restores it (zeroing velocity and force) at both
//! [`ParticleSimScheduleSet::PreInitialIntegration`] and [`ParticleSimScheduleSet::PostForce`].

#![warn(missing_docs)]

use std::collections::HashMap;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;

use soil_core::{
    group_includes, stage_tables, Atom, CommResource, Config, GroupLookupError, GroupRegistry,
    ParticleSimScheduleSet, Real, ScheduleSetupSet,
};

/// Configuration for a `[[pin]]` translational position constraint.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct PinDef {
    /// Name of the atom group to pin.
    pub group: String,
}

/// Captured initial positions for `[[pin]]` groups, populated lazily on first populated mask.
#[derive(Default)]
pub struct PinState {
    /// Captured positions keyed by `group_name -> global_tag -> [x, y, z]`.
    pub captured: HashMap<String, HashMap<u32, [f64; 3]>>,
}

/// Resource storing all configured `[[pin]]` definitions.
pub struct PinRegistry {
    /// Configured `[[pin]]` entries.
    pub pins: Vec<PinDef>,
}

/// Plugin registering `[[pin]]` translational position constraints.
pub struct SoilFixesPlugin;

impl Plugin for SoilFixesPlugin {
    fn default_config(&self) -> Option<&str> {
        Some(
            r#"# [[pin]]
# group = "anchor"   # hard translational constraint: pos/vel/force restored every step"#,
        )
    }

    fn build(&self, app: &mut App) {
        let config = app
            .get_resource_ref::<Config>()
            .expect("Config resource must exist before SoilFixesPlugin");
        let registry = PinRegistry {
            pins: config.parse_array::<PinDef>("pin"),
        };
        drop(config);
        install_pins(app, registry);
    }

    fn try_build(&self, app: &mut App) -> Result<(), AppError> {
        let registry = if let Some(config) = app.get_resource_ref::<Config>() {
            let pins = config
                .try_parse_array::<PinDef>("pin")
                .map_err(|error| AppError::message(error.to_string()))?;
            let groups = stage_tables(&config)
                .map_err(|error| AppError::message(error.to_string()))?
                .into_iter()
                .map(Config::from_table)
                .map(|stage| stage.try_parse_array::<soil_core::GroupDef>("group"))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|error| AppError::message(error.to_string()))?;
            for pin in &pins {
                if pin.group != "all"
                    && !groups
                        .iter()
                        .any(|stage| stage.iter().any(|group| group.name == pin.group))
                {
                    return Err(AppError::message(format!(
                        "fix pin: group '{}' is not declared in [[group]]",
                        pin.group
                    )));
                }
            }
            PinRegistry { pins }
        } else {
            PinRegistry { pins: Vec::new() }
        };

        install_pins(app, registry);
        Ok(())
    }
}

fn install_pins(app: &mut App, registry: PinRegistry) {
    if registry.pins.is_empty() {
        app.add_resource(registry);
        return;
    }

    app.add_resource(registry)
        .add_resource(PinState::default())
        .add_setup_system(setup_pins, ScheduleSetupSet::PostSetup)
        .add_update_system(apply_pin, ParticleSimScheduleSet::PreInitialIntegration)
        .add_update_system(apply_pin, ParticleSimScheduleSet::PostForce);
}

fn setup_pins(registry: Res<PinRegistry>, comm: Res<CommResource>, groups: Res<GroupRegistry>) {
    for f in &registry.pins {
        groups
            .validate_name(&f.group, "fix pin")
            .expect("pin group names are validated by SoilFixesPlugin::try_build");
    }
    if comm.rank() != 0 {
        return;
    }
    for f in &registry.pins {
        println!(
            "Fix pin: group='{}' (hard translational constraint)",
            f.group
        );
    }
}

fn apply_pin_impl(
    atoms: &mut Atom,
    registry: &PinRegistry,
    groups: &GroupRegistry,
    state: &mut PinState,
) -> Result<(), GroupLookupError> {
    let nlocal = atoms.nlocal() as usize;

    for def in &registry.pins {
        let group = groups.try_get(&def.group)?;
        if group.mask.is_empty() {
            continue;
        }

        // Keyed by global tag so pinned atoms stay attached after MPI migration.
        let pinned = state.captured.entry(def.group.clone()).or_insert_with(|| {
            let mut map = HashMap::new();
            for i in 0..nlocal {
                if group_includes(Some(&group.mask), i) {
                    map.insert(atoms.tag[i], atoms.pos[i].map(f64::from));
                }
            }
            map
        });

        for i in 0..nlocal {
            if group_includes(Some(&group.mask), i) {
                if let Some(&pos) = pinned.get(&atoms.tag[i]) {
                    atoms.pos[i] = pos.map(|c| c as Real);
                }
                atoms.vel[i] = [0.0; 3];
                atoms.force[i] = [0.0; 3];
            }
        }
    }

    Ok(())
}

fn apply_pin(
    mut atoms: ResMut<Atom>,
    registry: Res<PinRegistry>,
    groups: Res<GroupRegistry>,
    mut state: ResMut<PinState>,
) {
    if let Err(err) = apply_pin_impl(&mut atoms, &registry, &groups, &mut state) {
        eprintln!("ERROR: fix pin: {err}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use grass_app::App;
    use soil_core::group::GroupDef;

    fn make_atoms(n: usize) -> Atom {
        let mut atom = Atom::new();
        for i in 0..n {
            // SAFETY: Core-only test fixture with no registered AtomData extensions;
            // layout is set immediately below to match the `n` pushed rows.
            unsafe { atom.push_test_atom(i as u32, [i as f64, 0.0, 0.0], 0.5, 1.0) };
        }
        // SAFETY: Core-only fixture with `n` local rows, 0 ghost rows, and no extensions.
        unsafe { atom.set_layout_unchecked(n as u32, 0, n as u64) };
        atom.dt = 0.001;
        atom
    }

    #[test]
    fn unknown_pin_group_is_returned_during_fallible_registration() {
        let mut app = App::new();
        app.add_resource(Config::from_str("[[pin]]\ngroup = 'missing'\n"));
        let error = match app.try_add_plugins(SoilFixesPlugin) {
            Ok(_) => panic!("unknown pin group unexpectedly registered"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("group 'missing'"));
    }

    fn make_group_registry(name: &str, mask: Vec<bool>) -> GroupRegistry {
        let count = mask.iter().filter(|&&m| m).count();
        let mut registry = GroupRegistry::new();
        registry.groups.push(soil_core::Group {
            name: name.to_string(),
            def: GroupDef {
                name: name.to_string(),
                atom_types: None,
                region: None,
                dynamic: None,
            },
            mask,
            count,
        });
        registry
    }

    fn make_pin_registry(group: &str) -> PinRegistry {
        PinRegistry {
            pins: vec![PinDef {
                group: group.to_string(),
            }],
        }
    }

    #[test]
    fn pin_captures_initial_position_and_zeros_state() {
        let mut atoms = make_atoms(2);
        atoms.pos[0] = [1.0, 2.0, 3.0];
        atoms.vel[0] = [0.1, 0.2, 0.3];
        atoms.force[0] = [10.0, 20.0, 30.0];

        let groups = make_group_registry("anchor", vec![true, false]);
        let registry = make_pin_registry("anchor");
        let state = PinState::default();

        let mut app = App::new();
        app.add_resource(atoms);
        app.add_resource(groups);
        app.add_resource(registry);
        app.add_resource(state);
        app.add_update_system(apply_pin, ParticleSimScheduleSet::PostForce);
        app.organize_systems();
        app.run();

        let a = app.get_resource_ref::<Atom>().unwrap();
        assert_eq!(a.pos[0], [1.0, 2.0, 3.0]);
        assert_eq!(a.vel[0], [0.0, 0.0, 0.0]);
        assert_eq!(a.force[0], [0.0, 0.0, 0.0]);

        let s = app.get_resource_ref::<PinState>().unwrap();
        assert_eq!(s.captured["anchor"].len(), 1);
        assert_eq!(s.captured["anchor"][&a.tag[0]], [1.0, 2.0, 3.0]);
    }

    #[test]
    fn pin_restores_position_from_preloaded_state() {
        let mut atoms = make_atoms(1);
        atoms.pos[0] = [5.123, 5.456, 5.789];
        atoms.vel[0] = [99.0, 99.0, 99.0];
        atoms.force[0] = [42.0, 42.0, 42.0];
        let tag = atoms.tag[0];

        let groups = make_group_registry("anchor", vec![true]);
        let registry = make_pin_registry("anchor");
        let mut state = PinState::default();
        let mut captured = HashMap::new();
        captured.insert(tag, [5.0, 5.0, 5.0]);
        state.captured.insert("anchor".to_string(), captured);

        let mut app = App::new();
        app.add_resource(atoms);
        app.add_resource(groups);
        app.add_resource(registry);
        app.add_resource(state);
        app.add_update_system(apply_pin, ParticleSimScheduleSet::PreInitialIntegration);
        app.organize_systems();
        app.run();

        let a = app.get_resource_ref::<Atom>().unwrap();
        assert_eq!(a.pos[0], [5.0, 5.0, 5.0]);
        assert_eq!(a.vel[0], [0.0, 0.0, 0.0]);
        assert_eq!(a.force[0], [0.0, 0.0, 0.0]);
    }

    #[test]
    fn pin_lookup_is_tag_based_and_survives_reordering() {
        let mut atoms = make_atoms(2);
        atoms.tag[0] = 20;
        atoms.tag[1] = 10;
        atoms.pos[0] = [999.0, 0.0, 0.0];
        atoms.pos[1] = [7.999, 0.0, 0.0];

        let groups = make_group_registry("anchor", vec![false, true]);
        let registry = make_pin_registry("anchor");
        let mut state = PinState::default();
        let mut captured = HashMap::new();
        captured.insert(10u32, [7.0, 0.0, 0.0]);
        state.captured.insert("anchor".to_string(), captured);

        let mut app = App::new();
        app.add_resource(atoms);
        app.add_resource(groups);
        app.add_resource(registry);
        app.add_resource(state);
        app.add_update_system(apply_pin, ParticleSimScheduleSet::PreInitialIntegration);
        app.organize_systems();
        app.run();

        let a = app.get_resource_ref::<Atom>().unwrap();
        assert_eq!(a.tag[1], 10, "A's tag preserved");
        assert_eq!(
            a.pos[1],
            [7.0, 0.0, 0.0],
            "pin restored A by tag, not index"
        );
        assert_eq!(
            a.pos[0],
            [999.0, 0.0, 0.0],
            "B untouched (not in pin group)"
        );
    }

    #[test]
    fn pin_noop_when_mask_empty() {
        let mut atoms = make_atoms(1);
        atoms.pos[0] = [1.0, 0.0, 0.0];
        let mut groups = make_group_registry("anchor", vec![]);
        groups.groups[0].mask.clear();
        let registry = make_pin_registry("anchor");
        let state = PinState::default();

        let mut app = App::new();
        app.add_resource(atoms);
        app.add_resource(groups);
        app.add_resource(registry);
        app.add_resource(state);
        app.add_update_system(apply_pin, ParticleSimScheduleSet::PreInitialIntegration);
        app.organize_systems();
        app.run();

        let s = app.get_resource_ref::<PinState>().unwrap();
        assert!(
            s.captured.is_empty(),
            "no group captured when mask is empty"
        );
        let a = app.get_resource_ref::<Atom>().unwrap();
        assert_eq!(a.pos[0], [1.0, 0.0, 0.0], "pos untouched when mask empty");
    }

    #[test]
    fn pin_misspelled_group_returns_clean_error() {
        let mut atoms = make_atoms(1);
        let groups = make_group_registry("anchor", vec![true]);
        let registry = make_pin_registry("anchro");
        let mut state = PinState::default();

        let err = apply_pin_impl(&mut atoms, &registry, &groups, &mut state).unwrap_err();
        assert_eq!(err.name, "anchro");
        assert_eq!(err.available, vec!["anchor".to_string()]);
        assert_eq!(
            err.to_string(),
            "group 'anchro' not found; available groups: anchor"
        );
        assert!(state.captured.is_empty());
    }
}
