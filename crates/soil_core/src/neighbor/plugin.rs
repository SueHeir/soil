//! Neighbor plugin registration and setup systems.

use std::any::TypeId;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;

use super::{
    bin_neighbor_list, decide_rebuild, rebuild::global_max_radius, sort_atoms_by_bin, Neighbor,
    NeighborConfig,
};
use crate::{
    Atom, CommResource, CommState, Config, Domain, ParticleSimScheduleSet, ScheduleSetupSet,
};

/// Type-level label for [`neighbor_setup`].
pub struct NeighborSetupSystem;
impl SystemLabel for NeighborSetupSystem {
    const NAME: &'static str = "neighbor_setup";
}
/// Stable scheduler key for [`neighbor_setup`].
pub const NEIGHBOR_SETUP: SystemKey<NeighborSetupSystem> = SystemKey::new();

/// Type-level label for [`decide_rebuild`].
pub struct DecideRebuildSystem;
impl SystemLabel for DecideRebuildSystem {
    const NAME: &'static str = "decide_rebuild";
}
/// Stable scheduler key for [`decide_rebuild`].
pub const DECIDE_REBUILD: SystemKey<DecideRebuildSystem> = SystemKey::new();

/// Type-level label for [`sort_atoms_by_bin`].
pub struct SortAtomsSystem;
impl SystemLabel for SortAtomsSystem {
    const NAME: &'static str = "sort_atoms";
}
/// Stable scheduler key for [`sort_atoms_by_bin`].
pub const SORT_ATOMS: SystemKey<SortAtomsSystem> = SystemKey::new();

/// Registers neighbor-list configuration, rebuild policy, spatial sorting, and bin-list construction.
pub struct NeighborPlugin;

impl Plugin for NeighborPlugin {
    fn provides(&self) -> Vec<&str> {
        vec!["neighbor_list"]
    }

    fn default_config(&self) -> Option<&str> {
        Some(
            r#"[neighbor]
# Skin fraction multiplier for neighbor list cutoff
skin_fraction = 1.0
# Bin size for bin-based neighbor list
bin_size = 1.0
# Rebuild every N steps (0 = displacement-based only)
every = 0
# Also check displacement when every > 0 (like LAMMPS "check yes")
check = true
# Sort atoms by spatial bin every N steps for cache locality (0 = disabled)
sort_every = 1000
# Newton's third law optimization (true = half list + reverse comm, false = full list)
newton = true
# Neighbor distance kernel: scalar or simd (falls back to scalar if unsupported)
distance_kernel = "scalar""#,
        )
    }

    fn build(&self, app: &mut App) {
        Config::load::<NeighborConfig>(app, "neighbor");

        app.add_resource(Neighbor::new())
            .add_resource(CurrentState(CommState::FullRebuild))
            .add_setup_system(neighbor_read_input, ScheduleSetupSet::Setup)
            .add_setup_system(
                neighbor_setup.label(NEIGHBOR_SETUP),
                ScheduleSetupSet::PostSetup,
            );

        app.add_update_system(
            decide_rebuild
                .label(DECIDE_REBUILD)
                .before(crate::remove_ghost_atoms)
                .run_if(in_state(CommState::CommunicateOnly)),
            ParticleSimScheduleSet::PreExchange,
        );
        app.add_update_system(
            super::rebuild::refresh_cutoff
                .before(SORT_ATOMS)
                .run_if(in_state(CommState::FullRebuild)),
            ParticleSimScheduleSet::PreNeighbor,
        );
        app.add_update_system(
            sort_atoms_by_bin.label(SORT_ATOMS).before(crate::BORDERS),
            ParticleSimScheduleSet::PreNeighbor,
        );
        app.add_update_system(
            bin_neighbor_list.run_if(in_state(CommState::FullRebuild)),
            ParticleSimScheduleSet::Neighbor,
        );
    }
}

/// Leaves the pair list out of every rebuild, for apps that search only the bins.
///
/// Rebuilds still wrap, migrate, sort, exchange ghosts and fill the bins exactly as before. The
/// list is built after all if any plugin of the app declares `"neighbor_list"` in
/// [`Plugin::requires`]; reading it otherwise panics. The choice is made by [`App::start`] and
/// [`App::try_prepare`]. An app set up with [`App::prepare`] keeps the list.
#[derive(Clone, Copy, Debug, Default)]
pub struct SkipPairListPlugin;

impl Plugin for SkipPairListPlugin {
    fn is_unique(&self) -> bool {
        false
    }

    fn build(&self, app: &mut App) {
        app.add_fallible_setup_system(
            "choose whether to build the neighbor pair list",
            |app: &mut App| {
                let list = CapabilityId::new("neighbor_list");
                let required = app
                    .plugin_contracts()
                    .plugins
                    .iter()
                    .any(|plugin| plugin.requires.contains(&list));
                app.resource_cell(TypeId::of::<Neighbor>())
                    .ok_or_else(|| AppError::message("SkipPairListPlugin needs NeighborPlugin"))?
                    .borrow_mut()
                    .downcast_mut::<Neighbor>()
                    .expect("resource cells hold the type they are keyed by")
                    .skip_pair_list = !required;
                Ok(())
            },
            ScheduleSetupSet::PostSetup,
        );
    }
}

/// Copies `[neighbor]` config values into the [`Neighbor`] resource.
pub fn neighbor_read_input(
    config: Res<NeighborConfig>,
    mut neighbor: ResMut<Neighbor>,
    comm: Res<CommResource>,
) {
    neighbor.skin_fraction = config.skin_fraction;
    neighbor.bin_min_size = config.bin_size;
    neighbor.every = config.every;
    neighbor.check = config.check;
    neighbor.sort_every = config.sort_every;
    neighbor.newton = config.newton;
    neighbor.distance_kernel = config.distance_kernel;
    if comm.rank() == 0 {
        let rebuild_str = if config.every == 0 {
            "displacement".to_string()
        } else if config.check {
            format!("every {} + check", config.every)
        } else {
            format!("every {}", config.every)
        };
        println!(
            "Neighbor: skin_fraction={} bin_size={} rebuild={} newton={} distance_kernel={:?}",
            config.skin_fraction,
            config.bin_size,
            rebuild_str,
            if config.newton { "on" } else { "off" },
            config.distance_kernel
        );
    }
}

/// Repeats [`neighbor_setup`] after the atoms it saw were replaced, without keeping their halo width.
pub fn repeat_neighbor_setup(
    config: Option<Res<NeighborConfig>>,
    neighbor: Option<ResMut<Neighbor>>,
    mut domain: ResMut<Domain>,
    atoms: ResMut<Atom>,
    comm: Res<CommResource>,
) {
    let (Some(config), Some(neighbor)) = (config, neighbor) else {
        return;
    };
    // A different value was set by a plugin since, so it must stay.
    if domain.ghost_cutoff == neighbor.ghost_cutoff {
        domain.ghost_cutoff = neighbor.requested_ghost_cutoff;
    }
    neighbor_setup(config, neighbor, domain, atoms, comm);
}

/// Computes the bin grid, ghost cutoff, and stencil from the global maximum atom cutoff radius.
pub fn neighbor_setup(
    _config: Res<NeighborConfig>,
    mut neighbor: ResMut<Neighbor>,
    mut domain: ResMut<Domain>,
    atoms: ResMut<Atom>,
    comm: Res<CommResource>,
) {
    // Global max via negated min: at PostSetup atoms may only exist on rank 0.
    let max_skin = global_max_radius(&atoms.cutoff_radius, &comm);
    neighbor.requested_ghost_cutoff = domain.ghost_cutoff;
    let report = comm.rank() == 0;
    configure_grid(&mut neighbor, &mut domain, &comm, max_skin, report);
}

/// Sets the cutoffs and the bins for the largest cutoff radius `max_skin`.
pub(super) fn configure_grid(
    neighbor: &mut Neighbor,
    domain: &mut Domain,
    comm: &CommResource,
    max_skin: f64,
    report: bool,
) {
    let max_cutoff = if max_skin > 0.0 {
        2.0 * max_skin * neighbor.skin_fraction
    } else {
        neighbor.bin_min_size
    };
    let displacement_buffer = if max_skin > 0.0 {
        (neighbor.skin_fraction - 1.0) * max_skin
    } else {
        0.0
    };
    let ghost_cut = (max_cutoff + 2.0 * displacement_buffer).max(domain.ghost_cutoff);
    neighbor.ghost_cutoff = ghost_cut;
    neighbor.cached_max_cutoff = max_cutoff;
    domain.ghost_cutoff = ghost_cut;
    if report {
        println!(
            "Neighbor: ghost_cutoff={:.4} (pair_cutoff={:.4} + buffer={:.4})",
            ghost_cut,
            max_cutoff,
            2.0 * displacement_buffer
        );
    }

    let required_bin = if comm.size() > 1 {
        max_cutoff * 0.5
    } else {
        max_cutoff
    };
    if neighbor.bin_min_size < required_bin {
        neighbor.bin_min_size = required_bin;
    }

    let min_bin = neighbor.bin_min_size;
    if (domain.sub_length[0] / min_bin < 1.0
        || domain.sub_length[1] / min_bin < 1.0
        || domain.sub_length[2] / min_bin < 1.0)
        && report
    {
        println!(
            "WARNING: subdomain smaller than bin_size in at least one dimension, clamping to 1 bin"
        );
    }

    super::grid::compute_bin_grid(neighbor, domain, comm.size());
    neighbor.pbc_flags = domain.periodic_flags();

    if report {
        println!(
            "Neighbor: bins {}x{}x{} (with ghost layers), {} forward stencil cells",
            neighbor.bin_count[0],
            neighbor.bin_count[1],
            neighbor.bin_count[2],
            neighbor.bin_stencil_forward.len()
        );
    }
}
