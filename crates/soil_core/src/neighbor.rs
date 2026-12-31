//! Neighbor list construction for particle simulations.

mod config;
mod csr;
mod grid;
mod pair_list;
mod plugin;
mod rebuild;
mod sorting;
mod state;

pub use config::{NeighborConfig, NeighborDistanceKernel};
pub use csr::PairIter;
pub use pair_list::bin_neighbor_list;
pub use plugin::{
    neighbor_read_input, neighbor_setup, repeat_neighbor_setup, DecideRebuildSystem,
    NeighborPlugin, NeighborSetupSystem, SkipPairListPlugin, SortAtomsSystem, DECIDE_REBUILD,
    NEIGHBOR_SETUP, SORT_ATOMS,
};
pub use rebuild::decide_rebuild;
pub use sorting::sort_atoms_by_bin;
pub use state::{classify_boundary_atoms, Neighbor};

#[inline(always)]
fn real_to_f64(v: crate::Real) -> f64 {
    #[cfg(feature = "precision-double")]
    {
        v
    }
    #[cfg(not(feature = "precision-double"))]
    {
        f64::from(v)
    }
}

#[inline(always)]
fn real_vec3(v: [crate::Real; 3]) -> [f64; 3] {
    [real_to_f64(v[0]), real_to_f64(v[1]), real_to_f64(v[2])]
}

#[cfg(test)]
mod ownership_tests;
#[cfg(test)]
mod tests;
