//! Core particle-simulation substrate for SOIL.

#![warn(missing_docs)]

// Allows `#[derive(soil_derive::AtomData)]` to resolve `soil_core::` in internal tests.
extern crate self as soil_core;

pub mod atom;
pub mod bond;
pub mod comm;
pub mod domain;
pub mod group;
pub mod input;
pub mod neighbor;
pub mod partition;
pub mod precision;
pub mod query;
pub mod region;
pub mod schedule;
pub mod startup;
pub mod tree;
pub mod virial;

/// Internal state controlling the communication/rebuild path each timestep.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum CommState {
    /// Full rebuild: run pbc, exchange, full borders, neighbor build.
    #[default]
    FullRebuild,
    /// Lightweight path: skip pbc/exchange, only forward-comm ghost positions.
    CommunicateOnly,
}

pub use atom::*;
pub use bond::*;
pub use comm::*;
pub use domain::*;
pub use group::{
    group_includes, restore_static_groups, static_group_records, Group, GroupDef, GroupLookupError,
    GroupPlugin, GroupRegistry, StaticGroupRecord,
};
pub use input::{load_toml, print_banner, Config, Input, InputPlugin};
pub use partition::ParticlePartitionDirectory;
pub use query::*;
pub use region::{Axis, Region, RegionSampleError, SurfaceResult};

pub use grass_io::{
    deep_merge, run_read_input, set_stage_name, update_cycle, validate_stages,
    FirstStageOnlyConfigs, RunConfig, RunPlugin, RunSchedule, RunState, StageConfig,
    StageOverrides, UpdateCycleSystem, RUN_NAMESPACE, UPDATE_CYCLE,
};

pub use neighbor::*;
pub use precision::{Accum, Real};
pub use schedule::*;
pub use startup::stage_tables;
pub use tree::{Monopole, Octree, OctreeNode};
pub use virial::*;

pub use toml;
