//! Atom groups: named subsets selected by type and/or spatial region.

use std::{any::Any, error::Error, fmt};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;

use crate::{
    apply_permutation_in_place, precision::real_to_f64, stage_tables, Atom, AtomData,
    AtomDataRegistry, Config, ParticleSimScheduleSet, Region, RunState, ScheduleSetupSet,
    StageOverrides,
};

// ── Config ──────────────────────────────────────────────────────────────────

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
/// Definition of a single atom group from TOML `[[group]]`.
pub struct GroupDef {
    /// Group name (used to reference the group elsewhere in the config).
    pub name: String,
    /// Atom types included in this group; `None` = all types (subject to `region`).
    #[serde(rename = "type", default)]
    pub atom_types: Option<Vec<u32>>,
    /// Spatial region filter (AND-combined with type filter if both present).
    #[serde(default)]
    pub region: Option<Region>,
    /// Whether region membership is re-evaluated every timestep instead of fixed at setup.
    /// Defaults to `true` if a region is set, `false` otherwise.
    ///
    /// A static region group keeps the atoms it selected when it was defined, wherever they
    /// move; atoms inserted later never join it. A group without a region always follows each
    /// atom's current type, so later insertions of that type do join.
    #[serde(default)]
    pub dynamic: Option<bool>,
}

impl GroupDef {
    /// Returns whether this group should be rebuilt every timestep.
    /// Smart default: dynamic if a region is set, static otherwise.
    pub fn is_dynamic(&self) -> bool {
        self.dynamic.unwrap_or(self.region.is_some())
    }

    fn is_static_region(&self) -> bool {
        self.region.is_some() && !self.is_dynamic()
    }
}

// ── Group ───────────────────────────────────────────────────────────────────

/// A named group with a boolean mask over local atoms.
#[derive(Debug)]
pub struct Group {
    /// Group name (matches [`GroupDef::name`]).
    pub name: String,
    /// The definition (type/region filters) this group was built from.
    pub def: GroupDef,
    /// Boolean membership mask over local atoms; `mask[i]` is `true` if atom `i` is in the group.
    pub mask: Vec<bool>,
    /// Number of local atoms in the group (count of `true` entries in `mask`).
    pub count: usize,
}

// ── GroupRegistry ───────────────────────────────────────────────────────────

/// Registry of all atom groups. Always contains a built-in "all" group.
pub struct GroupRegistry {
    /// All registered groups, including the built-in "all" group.
    pub groups: Vec<Group>,
}

/// Error returned when a named group lookup fails.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GroupLookupError {
    /// Requested group name.
    pub name: String,
    /// Group names present in the registry when the lookup was attempted.
    pub available: Vec<String>,
}

impl GroupLookupError {
    fn new(name: &str, available: Vec<String>) -> Self {
        Self {
            name: name.to_string(),
            available,
        }
    }
}

impl fmt::Display for GroupLookupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "group '{}' not found", self.name)?;
        if self.available.is_empty() {
            write!(f, "; no groups are currently registered")
        } else {
            write!(f, "; available groups: {}", self.available.join(", "))
        }
    }
}

impl Error for GroupLookupError {}

impl GroupRegistry {
    /// Create an empty registry (the "all" group is added during setup).
    pub fn new() -> Self {
        GroupRegistry { groups: Vec::new() }
    }

    /// Look up a group by name.
    pub fn get(&self, name: &str) -> Option<&Group> {
        self.groups.iter().find(|g| g.name == name)
    }

    /// Return the names of all registered groups.
    pub fn available_group_names(&self) -> Vec<String> {
        self.groups.iter().map(|g| g.name.clone()).collect()
    }

    /// Look up a group by name, returning available-group diagnostics if it is missing.
    pub fn try_get(&self, name: &str) -> Result<&Group, GroupLookupError> {
        self.get(name)
            .ok_or_else(|| GroupLookupError::new(name, self.available_group_names()))
    }

    /// Look up a group by name, panicking with a helpful message if not found.
    pub fn expect(&self, name: &str) -> &Group {
        self.try_get(name).unwrap_or_else(|err| panic!("{err}"))
    }

    /// Validate that a group name exists with contextual diagnostics.
    pub fn validate_name(&self, name: &str, context: &str) -> Result<(), GroupLookupError> {
        self.try_get(name)
            .map(|_| ())
            .map_err(|error| GroupLookupError {
                name: format!("{context}: {error}"),
                available: Vec::new(),
            })
    }

    /// Return the mask for a named group, or `None` if no group is specified (meaning "all atoms").
    pub fn mask_for(
        &self,
        group_name: &Option<String>,
    ) -> Result<Option<&[bool]>, GroupLookupError> {
        group_name
            .as_ref()
            .map(|gname| self.try_get(gname).map(|group| group.mask.as_slice()))
            .transpose()
    }
}

impl Default for GroupRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Returns `true` if atom `i` passes the group filter (or if no mask is active).
///
/// Rows appended since the last mask rebuild are not members yet.
#[inline(always)]
pub fn group_includes(mask: Option<&[bool]>, i: usize) -> bool {
    match mask {
        Some(m) => m.get(i).copied().unwrap_or(false),
        None => true,
    }
}

// ── Static region membership ────────────────────────────────────────────────

/// Bit 0 belongs to the built-in "all" group, so it is free to mark rows already classified.
const CLASSIFIED: u64 = 1;

/// Bits that survive the `f64` transport of [`AtomData::pack`] exactly.
const MEMBERSHIP_BITS: usize = f64::MANTISSA_DIGITS as usize;

/// Per-atom static region membership; bit `g` refers to `GroupRegistry::groups[g]`.
#[derive(Clone, Default)]
struct StaticMembership {
    bits: Vec<u64>,
}

impl AtomData for StaticMembership {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn snapshot(&self) -> Box<dyn AtomData> {
        Box::new(self.clone())
    }
    fn len(&self) -> usize {
        self.bits.len()
    }
    // SAFETY: caller appends the matching core and extension rows.
    unsafe fn push_default(&mut self) {
        self.bits.push(0);
    }
    fn reserve(&mut self, additional: usize) {
        self.bits.reserve(additional);
    }
    // SAFETY: caller truncates the core and every other extension to the same length.
    unsafe fn truncate(&mut self, n: usize) {
        self.bits.truncate(n);
    }
    // SAFETY: caller removes the same row from the core and every other extension.
    unsafe fn swap_remove(&mut self, i: usize) {
        self.bits.swap_remove(i);
    }
    fn pack(&self, i: usize, buf: &mut Vec<f64>) {
        buf.push(self.bits[i] as f64);
    }
    // SAFETY: caller appends the matching core and extension rows or rolls back.
    unsafe fn unpack(&mut self, buf: &[f64]) -> usize {
        self.bits.push(buf[0] as u64);
        1
    }
    // SAFETY: caller applies the same validated permutation to every other column.
    unsafe fn apply_permutation(&mut self, perm: &[usize], n: usize) {
        apply_permutation_in_place(&mut self.bits, perm, n, &mut Vec::new());
    }
    // SAFETY: caller applies the same validated permutation to every other column.
    unsafe fn apply_permutation_with_scratch(
        &mut self,
        perm: &[usize],
        n: usize,
        visited: &mut Vec<bool>,
    ) {
        apply_permutation_in_place(&mut self.bits, perm, n, visited);
    }
}

/// Registers the membership column before atoms exist, so insertion and restart both carry it.
fn register_static_membership(
    config: Res<Config>,
    atoms: Res<Atom>,
    mut registry: ResMut<AtomDataRegistry>,
) {
    let needed = stage_tables(&config)
        .unwrap_or_else(|error| panic!("{error}"))
        .into_iter()
        .flat_map(|stage| Config::from_table(stage).parse_array::<GroupDef>("group"))
        .chain(config.parse_array::<GroupDef>("group"))
        .any(|def| def.is_static_region());
    if needed && registry.get::<StaticMembership>().is_none() {
        registry
            .register_for_atoms(StaticMembership::default(), &atoms)
            .unwrap_or_else(|error| panic!("failed to register group membership: {error}"));
    }
}

/// Records which local atoms are in each static region group listed in `defined`.
///
/// With `keep_classified`, rows restored from a checkpoint retain their saved membership.
fn classify_static_groups(
    groups: &GroupRegistry,
    atoms: &Atom,
    registry: &AtomDataRegistry,
    defined: &[usize],
    keep_classified: bool,
) {
    let Some(mut membership) = registry.get_mut::<StaticMembership>() else {
        return;
    };
    for i in 0..atoms.nlocal as usize {
        let bits = &mut membership.bits[i];
        if keep_classified && *bits & CLASSIFIED != 0 {
            continue;
        }
        *bits |= CLASSIFIED;
        for &g in defined {
            let def = &groups.groups[g].def;
            if !def.is_static_region() {
                continue;
            }
            assert!(
                g < MEMBERSHIP_BITS,
                "static region group '{}' exceeds the limit of {MEMBERSHIP_BITS} groups",
                def.name
            );
            *bits &= !(1 << g);
            *bits |= u64::from(evaluate_membership(def, atoms, i)) << g;
        }
    }
}

// ── Membership evaluation ───────────────────────────────────────────────────

fn evaluate_membership(def: &GroupDef, atoms: &Atom, i: usize) -> bool {
    if let Some(ref types) = def.atom_types {
        if !types.contains(&atoms.atom_type[i]) {
            return false;
        }
    }
    if let Some(ref r) = def.region {
        let p = atoms.pos[i];
        if !r.contains(&[real_to_f64(p[0]), real_to_f64(p[1]), real_to_f64(p[2])]) {
            return false;
        }
    }
    true
}

fn rebuild_group_masks(groups: &mut GroupRegistry, atoms: &Atom, registry: &AtomDataRegistry) {
    let nlocal = atoms.nlocal as usize;
    let mut membership = registry.get_mut::<StaticMembership>();
    if let Some(membership) = membership.as_deref_mut() {
        // An atom inserted after setup is classified as "in no static region group".
        for bits in &mut membership.bits[..nlocal] {
            *bits |= CLASSIFIED;
        }
    }
    for (g, group) in groups.groups.iter_mut().enumerate() {
        group.mask.clear();
        if group.def.is_static_region() {
            let membership = membership
                .as_deref()
                .expect("static region groups must be declared in [[group]]");
            group.mask.extend(
                membership.bits[..nlocal]
                    .iter()
                    .map(|bits| bits >> g & 1 == 1),
            );
        } else {
            group
                .mask
                .extend((0..nlocal).map(|i| evaluate_membership(&group.def, atoms, i)));
        }
        group.count = group.mask.iter().filter(|&&member| member).count();
    }
}

// ── Plugin ──────────────────────────────────────────────────────────────────

/// Registers group setup and per-step rebuild systems.
pub struct GroupPlugin;

impl Plugin for GroupPlugin {
    fn default_config(&self) -> Option<&str> {
        Some(
            r#"# Atom groups — named subsets for selective operations.
# [[group]]
# name = "mobile"
# type = [1, 2]                                              # optional: match atom_type
# region = { type = "block", min = [0, 0, 0], max = [5, 5, 5] }  # optional: spatial region
# dynamic = false                                            # optional: lock region membership at setup; atoms inserted later never join (default: true if region set, false otherwise)"#,
        )
    }

    fn build(&self, app: &mut App) {
        install_groups(app);
    }

    fn try_build(&self, app: &mut App) -> Result<(), AppError> {
        if let Some(config) = app.get_resource_ref::<Config>() {
            config
                .try_parse_array::<GroupDef>("group")
                .map_err(|error| AppError::message(error.to_string()))?;
        }
        install_groups(app);
        Ok(())
    }
}

fn install_groups(app: &mut App) {
    app.add_resource(GroupRegistry::new())
        .add_setup_system(
            register_static_membership.run_if(first_stage_only()),
            ScheduleSetupSet::PreSetup,
        )
        .add_setup_system(setup_groups, ScheduleSetupSet::PostSetup)
        .add_update_system(
            rebuild_groups.run_if(stage_starts),
            ParticleSimScheduleSet::Setup,
        )
        .add_update_system(rebuild_groups, ParticleSimScheduleSet::PreForce);
}

/// Restart and other setup systems may replace rows after [`setup_groups`] built the masks.
fn stage_starts(
    run_state: Option<Res<RunState>>,
    scheduler_manager: Res<SchedulerManager>,
) -> bool {
    run_state.is_none_or(|state| {
        let steps_done = state.cycle_count.get(scheduler_manager.index);
        steps_done.is_none_or(|&steps| steps == 0)
    })
}

// ── Systems ─────────────────────────────────────────────────────────────────

/// Setup system: build the [`GroupRegistry`] from the config's `[[group]]`
/// definitions (plus the built-in "all" group) and populate initial masks.
pub fn setup_groups(
    config: Res<Config>,
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    comm: Res<crate::CommResource>,
    mut groups: ResMut<GroupRegistry>,
    stage_overrides: Res<StageOverrides>,
    scheduler_manager: Res<SchedulerManager>,
) {
    let index = scheduler_manager.index;
    let mut defined = Vec::new();

    if index == 0 {
        // First stage: parse global [[group]] config
        let defs = config.parse_array::<GroupDef>("group");

        // Always start with the built-in "all" group.
        groups.groups.clear();
        groups.groups.push(Group {
            name: "all".to_string(),
            def: GroupDef {
                name: "all".to_string(),
                atom_types: None,
                region: None,
                dynamic: None,
            },
            mask: Vec::new(),
            count: 0,
        });

        for def in defs {
            if def.name == "all" {
                if comm.rank() == 0 {
                    eprintln!("WARNING: Cannot redefine built-in group 'all', skipping.");
                }
                continue;
            }
            if comm.rank() == 0 {
                println!("Group '{}': {:?}", def.name, def);
            }
            groups.groups.push(Group {
                name: def.name.clone(),
                def,
                mask: Vec::new(),
                count: 0,
            });
        }
        defined.extend(0..groups.groups.len());
    } else if stage_overrides.table.contains_key("group") {
        // Later stage with group overrides: merge/overlay by name
        let stage_defs: Vec<GroupDef> = stage_overrides.section("group");
        for def in stage_defs {
            if def.name == "all" {
                if comm.rank() == 0 {
                    eprintln!("WARNING: Cannot redefine built-in group 'all', skipping.");
                }
                continue;
            }
            if let Some(g) = groups.groups.iter().position(|g| g.name == def.name) {
                if comm.rank() == 0 {
                    println!(
                        "Stage {}: redefining group '{}': {:?}",
                        index, def.name, def
                    );
                }
                groups.groups[g].def = def;
                defined.push(g);
            } else {
                // Add new group
                if comm.rank() == 0 {
                    println!("Stage {}: adding group '{}': {:?}", index, def.name, def);
                }
                defined.push(groups.groups.len());
                groups.groups.push(Group {
                    name: def.name.clone(),
                    def,
                    mask: Vec::new(),
                    count: 0,
                });
            }
        }
    }
    // else: no group overrides in this stage, keep existing groups as-is

    classify_static_groups(&groups, &atoms, &registry, &defined, index == 0);
    rebuild_group_masks(&mut groups, &atoms, &registry);
}

/// Per-step system: realign every group's mask and count with the current local rows.
pub fn rebuild_groups(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    mut groups: ResMut<GroupRegistry>,
) {
    rebuild_group_masks(&mut groups, &atoms, &registry);
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use grass_app::App;

    #[test]
    fn malformed_group_is_returned_by_fallible_plugin_registration() {
        let mut app = App::new();
        app.add_resource(Config::from_str("[[group]]\nname = 7\n"));

        let error = match app.try_add_plugins(GroupPlugin) {
            Ok(_) => panic!("malformed configuration unexpectedly registered"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("invalid type"),
            "unexpected error: {error}"
        );
    }

    fn make_atom(positions: &[(f64, f64, f64)], types: &[u32]) -> Atom {
        let mut atom = Atom::new();
        for (i, (px, py, pz)) in positions.iter().enumerate() {
            atom.push_test_atom(i as u32, [*px, *py, *pz], 0.5, 1.0);
            atom.atom_type[i] = types[i];
        }
        atom.nlocal = positions.len() as u32;
        atom
    }

    fn make_group_def(name: &str, types: Option<Vec<u32>>, region: Option<Region>) -> GroupDef {
        GroupDef {
            name: name.to_string(),
            atom_types: types,
            region,
            dynamic: None,
        }
    }

    #[test]
    fn test_all_group_always_exists() {
        let mut registry = GroupRegistry::new();
        registry.groups.push(Group {
            name: "all".to_string(),
            def: make_group_def("all", None, None),
            mask: Vec::new(),
            count: 0,
        });
        let atom = make_atom(&[(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)], &[0, 1]);
        rebuild_group_masks(&mut registry, &atom, &AtomDataRegistry::new());
        let all = registry.expect("all");
        assert_eq!(all.count, 2);
        assert!(all.mask.iter().all(|&m| m));
    }

    #[test]
    fn test_type_filter() {
        let atom = make_atom(
            &[(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2.0, 2.0, 2.0)],
            &[0, 1, 0],
        );
        let def = make_group_def("type0", Some(vec![0]), None);
        let mut registry = GroupRegistry::new();
        registry.groups.push(Group {
            name: "type0".to_string(),
            def,
            mask: Vec::new(),
            count: 0,
        });
        rebuild_group_masks(&mut registry, &atom, &AtomDataRegistry::new());
        let g = registry.expect("type0");
        assert_eq!(g.count, 2);
        assert_eq!(g.mask, vec![true, false, true]);
    }

    #[test]
    fn test_region_filter() {
        let atom = make_atom(
            &[(0.0, 0.0, 1.0), (0.0, 0.0, 3.0), (0.0, 0.0, 5.0)],
            &[0, 0, 0],
        );
        let def = make_group_def(
            "bottom",
            None,
            Some(Region::Block {
                min: [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0],
                max: [f64::INFINITY, f64::INFINITY, 4.0],
            }),
        );
        let mut registry = GroupRegistry::new();
        registry.groups.push(Group {
            name: "bottom".to_string(),
            def,
            mask: Vec::new(),
            count: 0,
        });
        rebuild_group_masks(&mut registry, &atom, &AtomDataRegistry::new());
        let g = registry.expect("bottom");
        assert_eq!(g.count, 2);
        assert_eq!(g.mask, vec![true, true, false]);
    }

    #[test]
    fn test_combined_type_and_region() {
        let atom = make_atom(
            &[(0.0, 0.0, 1.0), (0.0, 0.0, 3.0), (0.0, 0.0, 5.0)],
            &[0, 1, 0],
        );
        let def = make_group_def(
            "combo",
            Some(vec![0]),
            Some(Region::Block {
                min: [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0],
                max: [f64::INFINITY, f64::INFINITY, 4.0],
            }),
        );
        let mut registry = GroupRegistry::new();
        registry.groups.push(Group {
            name: "combo".to_string(),
            def,
            mask: Vec::new(),
            count: 0,
        });
        rebuild_group_masks(&mut registry, &atom, &AtomDataRegistry::new());
        let g = registry.expect("combo");
        assert_eq!(g.count, 1); // only atom 0 (type 0, z=1.0)
        assert_eq!(g.mask, vec![true, false, false]);
    }

    #[test]
    fn test_empty_group() {
        let atom = make_atom(&[(0.0, 0.0, 1.0), (0.0, 0.0, 3.0)], &[0, 0]);
        let def = make_group_def("empty", Some(vec![99]), None);
        let mut registry = GroupRegistry::new();
        registry.groups.push(Group {
            name: "empty".to_string(),
            def,
            mask: Vec::new(),
            count: 0,
        });
        rebuild_group_masks(&mut registry, &atom, &AtomDataRegistry::new());
        let g = registry.expect("empty");
        assert_eq!(g.count, 0);
        assert!(g.mask.iter().all(|&m| !m));
    }

    #[test]
    fn missing_group_lookup_reports_available_groups() {
        let mut registry = GroupRegistry::new();
        registry.groups.push(Group {
            name: "mobile".to_string(),
            def: make_group_def("mobile", None, None),
            mask: vec![true, false],
            count: 1,
        });
        registry.groups.push(Group {
            name: "wall".to_string(),
            def: make_group_def("wall", None, None),
            mask: vec![false, true],
            count: 1,
        });

        let err = registry.try_get("moblie").unwrap_err();
        assert_eq!(err.name, "moblie");
        assert_eq!(
            err.available,
            vec!["mobile".to_string(), "wall".to_string()]
        );
        assert_eq!(
            err.to_string(),
            "group 'moblie' not found; available groups: mobile, wall"
        );
    }

    #[test]
    fn mask_for_returns_error_for_misspelled_group() {
        let mut registry = GroupRegistry::new();
        registry.groups.push(Group {
            name: "mobile".to_string(),
            def: make_group_def("mobile", None, None),
            mask: vec![true, false],
            count: 1,
        });

        assert_eq!(registry.mask_for(&None).unwrap(), None);
        assert_eq!(
            registry.mask_for(&Some("mobile".to_string())).unwrap(),
            Some(&[true, false][..])
        );

        let err = registry.mask_for(&Some("moblie".to_string())).unwrap_err();
        assert_eq!(
            err.to_string(),
            "group 'moblie' not found; available groups: mobile"
        );
    }

    #[test]
    fn test_is_dynamic_defaults() {
        // Type-only group: static by default
        let def = make_group_def("type_only", Some(vec![1]), None);
        assert!(!def.is_dynamic());

        // Region group: dynamic by default
        let def = make_group_def(
            "region",
            None,
            Some(Region::Block {
                min: [0.0, 0.0, 0.0],
                max: [1.0, 1.0, 1.0],
            }),
        );
        assert!(def.is_dynamic());

        // No filters (like "all"): static by default
        let def = make_group_def("all", None, None);
        assert!(!def.is_dynamic());
    }

    #[test]
    fn test_is_dynamic_explicit() {
        // Explicitly dynamic type-only group
        let mut def = make_group_def("type_dyn", Some(vec![1]), None);
        def.dynamic = Some(true);
        assert!(def.is_dynamic());

        // Explicitly static region group
        let mut def = make_group_def(
            "region_static",
            None,
            Some(Region::Block {
                min: [0.0, 0.0, 0.0],
                max: [1.0, 1.0, 1.0],
            }),
        );
        def.dynamic = Some(false);
        assert!(!def.is_dynamic());
    }

    #[test]
    fn test_static_type_group_realigns_a_stale_mask() {
        let atom = make_atom(
            &[(0.0, 0.0, 1.0), (0.0, 0.0, 3.0), (0.0, 0.0, 5.0)],
            &[0, 1, 0],
        );
        let def = make_group_def("type0", Some(vec![0]), None);
        assert!(!def.is_dynamic());
        let mut registry = GroupRegistry::new();
        registry.groups.push(Group {
            name: "type0".to_string(),
            def,
            mask: vec![false, true],
            count: 1,
        });

        rebuild_group_masks(&mut registry, &atom, &AtomDataRegistry::new());
        assert_eq!(registry.expect("type0").mask, vec![true, false, true]);
        assert_eq!(registry.expect("type0").count, 2);
    }

    #[test]
    fn test_dynamic_group_rebuilds_every_time() {
        let atom = make_atom(
            &[(0.0, 0.0, 1.0), (0.0, 0.0, 3.0), (0.0, 0.0, 5.0)],
            &[0, 0, 0],
        );

        // Create a dynamic region group
        let def = make_group_def(
            "bottom",
            None,
            Some(Region::Block {
                min: [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0],
                max: [f64::INFINITY, f64::INFINITY, 4.0],
            }),
        );
        assert!(def.is_dynamic());

        let mut registry = GroupRegistry::new();
        registry.groups.push(Group {
            name: "bottom".to_string(),
            def,
            mask: Vec::new(),
            count: 0,
        });

        // First rebuild
        rebuild_group_masks(&mut registry, &atom, &AtomDataRegistry::new());
        assert_eq!(registry.expect("bottom").count, 2);

        // Manually change mask
        registry.groups[0].mask = vec![false, false, false];
        registry.groups[0].count = 0;

        // Second rebuild: dynamic group gets rebuilt
        rebuild_group_masks(&mut registry, &atom, &AtomDataRegistry::new());
        assert_eq!(registry.expect("bottom").count, 2);
        assert_eq!(registry.expect("bottom").mask, vec![true, true, false]);
    }

    #[test]
    fn test_dynamic_field_deserializes() {
        let toml_str = r#"
[[group]]
name = "static_type"
type = [1]

[[group]]
name = "dynamic_region"
region = { type = "block", min = [0, 0, 0], max = [1, 1, 1] }

[[group]]
name = "explicit_static_region"
region = { type = "block", min = [0, 0, 0], max = [1, 1, 1] }
dynamic = false

[[group]]
name = "explicit_dynamic_type"
type = [2]
dynamic = true
"#;
        let table: toml::Table = toml_str.parse().unwrap();
        let defs: Vec<GroupDef> = table.get("group").unwrap().clone().try_into().unwrap();

        assert_eq!(defs.len(), 4);
        assert!(!defs[0].is_dynamic()); // type-only, no explicit → false
        assert!(defs[1].is_dynamic()); // region, no explicit → true
        assert!(!defs[2].is_dynamic()); // region, explicit false
        assert!(defs[3].is_dynamic()); // type, explicit true
    }

    // ── Membership follows the particle ─────────────────────────────────────

    const STATIC_GROUPS: &str = r#"
[[group]]
name = "typed"
type = [1]

[[group]]
name = "wall"
region = { type = "block", min = [8, 0, 0], max = [10, 10, 10] }
dynamic = false
"#;

    /// Three atoms along x; tag 0 starts in the "wall" region and is the only type-1 atom.
    fn static_group_app(toml: &str) -> App {
        let mut app = App::new();
        app.add_resource(Config::from_str(toml));
        app.add_plugins(crate::AtomPlugin)
            .add_plugins(crate::RunPlugin)
            .add_plugins(GroupPlugin);
        app.add_resource(CurrentState(crate::CommState::CommunicateOnly));
        app.add_resource(crate::CommResource(Box::new(
            crate::SingleProcessComm::new(),
        )));
        let mut atoms = make_atom(
            &[(8.5, 5.0, 5.0), (5.5, 5.0, 5.0), (1.5, 5.0, 5.0)],
            &[1, 0, 0],
        );
        atoms.natoms = 3;
        app.add_resource(atoms);
        app
    }

    fn with_store<R>(app: &App, f: impl FnOnce(&mut crate::ParticleStore<'_>) -> R) -> R {
        let atoms = app.resource_cell(std::any::TypeId::of::<Atom>()).unwrap();
        let mut atoms = atoms.borrow_mut();
        let registry = app.get_resource_ref::<crate::AtomDataRegistry>().unwrap();
        f(&mut crate::ParticleStore::new(
            atoms.downcast_mut::<Atom>().unwrap(),
            &registry,
        ))
    }

    fn with_atoms(app: &App, f: impl FnOnce(&mut Atom)) {
        let atoms = app.resource_cell(std::any::TypeId::of::<Atom>()).unwrap();
        f(atoms.borrow_mut().downcast_mut::<Atom>().unwrap());
    }

    /// Sorted member tags, after checking that `mask` and `count` describe exactly the local rows.
    fn members(app: &App, name: &str) -> Vec<u32> {
        let atoms = app.get_resource_ref::<Atom>().unwrap();
        let groups = app.get_resource_ref::<GroupRegistry>().unwrap();
        let group = groups.expect(name);
        assert_eq!(group.mask.len(), atoms.nlocal as usize, "mask of '{name}'");
        let mut tags: Vec<u32> = (0..group.mask.len())
            .filter(|&i| group.mask[i])
            .map(|i| atoms.tag[i])
            .collect();
        assert_eq!(group.count, tags.len(), "count of '{name}'");
        tags.sort_unstable();
        tags
    }

    #[test]
    fn static_membership_follows_a_permutation() {
        let mut app = static_group_app(STATIC_GROUPS);
        app.prepare();
        app.run();
        with_store(&app, |store| {
            store.apply_permutation(&[2, 0, 1], &mut Vec::new())
        })
        .unwrap();
        // Swap who is inside the region: static membership must not notice.
        with_atoms(&app, |atoms| {
            for i in 0..3 {
                atoms.pos[i][0] = if atoms.tag[i] == 0 { 1.0 } else { 9.0 };
            }
        });
        app.run();
        assert_eq!(members(&app, "typed"), [0]);
        assert_eq!(members(&app, "wall"), [0]);
        assert_eq!(members(&app, "all"), [0, 1, 2]);
    }

    #[test]
    fn static_membership_follows_a_deletion() {
        let mut app = static_group_app(STATIC_GROUPS);
        app.prepare();
        app.run();
        with_store(&app, |store| store.swap_remove(0)).unwrap();
        app.run();
        assert!(members(&app, "typed").is_empty());
        assert!(members(&app, "wall").is_empty());
        assert_eq!(members(&app, "all"), [1, 2]);
    }

    #[test]
    fn inserted_atoms_join_type_groups_but_not_static_region_groups() {
        let mut app = static_group_app(STATIC_GROUPS);
        app.prepare();
        app.run();
        with_store(&app, |store| store.push_default_local(4)).unwrap();
        with_atoms(&app, |atoms| {
            atoms.tag[3] = 3;
            atoms.atom_type[3] = 1;
            atoms.pos[3] = [9.0, 5.0, 5.0];
        });
        app.run();
        assert_eq!(members(&app, "typed"), [0, 3]);
        assert_eq!(members(&app, "wall"), [0]);
        assert_eq!(members(&app, "all"), [0, 1, 2, 3]);
    }

    #[test]
    fn static_membership_migrates_between_ranks() {
        let mut source = static_group_app(STATIC_GROUPS);
        source.prepare();
        source.run();
        let mut target = static_group_app(STATIC_GROUPS);
        target.add_resource(Atom::new());
        target.prepare();
        target.run();

        with_atoms(&source, |atoms| atoms.pos[0][0] = 1.0);
        let mut payload = Vec::new();
        with_store(&source, |store| {
            store.pack_migrant(0, &mut payload)?;
            store.swap_remove(0)
        })
        .unwrap();
        with_store(&target, |store| store.append_migrant(&payload)).unwrap();
        source.run();
        target.run();

        assert!(members(&source, "wall").is_empty());
        assert_eq!(members(&target, "wall"), [0]);
        assert_eq!(members(&target, "typed"), [0]);
    }

    #[test]
    fn a_later_stage_reselects_only_the_groups_it_redefines() {
        let toml = r#"
[[group]]
name = "kept"
region = { type = "block", min = [8, 0, 0], max = [10, 10, 10] }
dynamic = false

[[group]]
name = "moved"
region = { type = "block", min = [8, 0, 0], max = [10, 10, 10] }
dynamic = false

[[run]]
steps = 1

[[run]]
steps = 1

[[run.group]]
name = "moved"
region = { type = "block", min = [0, 0, 0], max = [2, 10, 10] }
dynamic = false
"#;
        let mut app = static_group_app(toml);
        app.start();
        assert_eq!(members(&app, "kept"), [0]);
        assert_eq!(members(&app, "moved"), [2]);
    }

    #[test]
    fn overriding_the_group_list_in_every_stage_keeps_global_static_groups() {
        let toml = r#"
[[group]]
name = "wall"
region = { type = "block", min = [8, 0, 0], max = [10, 10, 10] }
dynamic = false

[[run]]
steps = 1

[[run.group]]
name = "typed"
type = [1]
"#;
        let mut app = static_group_app(toml);
        app.start();
        assert_eq!(members(&app, "wall"), [0]);
    }

    #[test]
    fn rows_beyond_the_mask_are_not_members() {
        assert!(group_includes(Some(&[true]), 0));
        assert!(!group_includes(Some(&[true]), 1));
    }
}
