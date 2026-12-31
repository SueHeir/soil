//! Neighbor-list runtime state and state-only helpers.

use super::NeighborDistanceKernel;

/// Neighbor list state: CSR indices, bin grid, and rebuild tracking.
pub struct Neighbor {
    /// Multiplier on pairwise cutoff: `(r_i + r_j) * skin_fraction`.
    pub skin_fraction: f64,
    /// CSR row offsets (`len == nlocal + 1`, or empty without a pair list); `neighbor_offsets[i]..neighbor_offsets[i+1]` is atom `i`'s slice.
    pub neighbor_offsets: Vec<u32>,
    /// CSR column indices (local or ghost atom indices).
    pub neighbor_indices: Vec<u32>,
    /// Minimum bin size configured by `[neighbor] bin_size`.
    pub bin_min_size: f64,
    /// Actual bin dimensions `[bx, by, bz]`.
    pub bin_size: [f64; 3],
    /// Number of bins `[nx, ny, nz]` including ghost layers.
    pub bin_count: [i32; 3],
    /// Local atom positions saved at the last neighbor build.
    pub last_build_pos: Vec<[f64; 3]>,
    /// Local atom cutoff radii saved at the last neighbor build.
    pub last_build_radius: Vec<f64>,
    /// Steps elapsed since the last neighbor list rebuild.
    pub steps_since_build: usize,
    /// Total atom count (local + ghost) at the last neighbor build.
    pub last_build_total: usize,
    /// Full simulation box lengths `[Lx, Ly, Lz]` for minimum-image displacement checks.
    pub pbc_box: [f64; 3],
    /// Periodic boundary flags per axis.
    pub pbc_flags: [bool; 3],
    /// Full stencil of ascending row-major cell offsets within cutoff.
    pub bin_stencil: Vec<i32>,
    /// Forward-only part (`offset > 0`) of `bin_stencil`.
    pub bin_stencil_forward: Vec<i32>,
    /// Full stencil excluding offset 0 for full neighbor lists.
    pub bin_stencil_nonself: Vec<i32>,
    /// Whether the self cell (offset 0) is included in the stencil.
    pub bin_stencil_self: bool,
    /// Lower-left corner of the bin grid including ghost layers.
    pub bin_origin: [f64; 3],
    /// Total number of bin cells (`nx * ny * nz`).
    pub bin_total_cells: usize,
    /// Rebuild every N steps (`0` = displacement-based only).
    pub every: usize,
    /// Whether to also check displacement when `every > 0`.
    pub check: bool,
    /// Communication cutoff for ghost atoms.
    pub ghost_cutoff: f64,
    /// Smallest local cutoff radius cached at the last rebuild.
    pub cached_min_skin: f64,
    /// Force a full rebuild, which reorders local atoms by spatial bin, every N steps (`0` = disabled).
    pub sort_every: usize,
    /// Steps elapsed since the last forced sort.
    pub sort_counter: usize,
    /// Reusable per-atom bin cell buffer.
    pub bin_atom_cell: Vec<u32>,
    /// Reusable per-cell count and write-cursor buffer.
    pub bin_count_arr: Vec<u32>,
    /// CSR bin offsets (`bin_start[c]..bin_start[c+1]` is cell `c`'s atom range).
    pub bin_start: Vec<u32>,
    /// Atom indices sorted by bin cell.
    pub bin_sorted_atoms: Vec<u32>,
    /// Inverse of `bin_sorted_atoms`: position of atom `i` in `bin_sorted_atoms`.
    pub bin_atom_sorted_idx: Vec<u32>,
    /// Atom positions reordered by bin for inner-loop cache locality.
    pub bin_sorted_pos: Vec<[f64; 3]>,
    /// Scratch per-atom cell buffer for spatial sorting.
    pub sort_cell: Vec<u32>,
    /// Scratch per-cell counts for spatial sorting.
    pub sort_counts: Vec<u32>,
    /// Scratch permutation buffer for spatial sorting.
    pub sort_perm: Vec<usize>,
    /// Scratch positions for permuting `last_build_pos`.
    pub sort_pos_scratch: Vec<[f64; 3]>,
    /// Scratch radii for permuting `last_build_radius`.
    pub sort_radius_scratch: Vec<f64>,
    /// Scratch visited flags for in-place permutation cycles.
    pub sort_permutation_visited: Vec<bool>,
    /// Post-permutation local cell indices cached by `sort_atoms_by_bin`.
    pub sorted_local_cell: Vec<u32>,
    /// Whether `sorted_local_cell` is valid for reuse in the next neighbor build.
    pub local_cells_valid: bool,
    /// Cached `(2 * r * skin_fraction)^2` when all local and ghost atoms share one cutoff radius.
    pub cached_uniform_cutoff_sq: Option<f64>,
    /// Maximum pairwise cutoff cached by `neighbor_setup`.
    pub cached_max_cutoff: f64,
    /// Newton's third law mode (`true` = half list + reverse comm, `false` = full list).
    pub newton: bool,
    /// Distance-filter kernel selected for neighbor construction.
    pub distance_kernel: NeighborDistanceKernel,
    /// Distinguishes a never-built neighbor state from one built with `nlocal == 0`.
    pub(super) has_built: bool,
    /// Number of ghosts binned below each cell, with the total last.
    pub(super) bin_ghosts_before: Vec<u32>,
    /// Whether rebuilds fill the bins but not the pair list.
    pub(super) skip_pair_list: bool,
    /// `Domain::ghost_cutoff` before the last `neighbor_setup` raised it.
    pub(super) requested_ghost_cutoff: f64,
}

impl Default for Neighbor {
    fn default() -> Self {
        Self::new()
    }
}

impl Neighbor {
    /// Creates an empty `Neighbor` populated later by [`neighbor_setup`](super::neighbor_setup).
    pub fn new() -> Self {
        Neighbor {
            skin_fraction: 1.0,
            neighbor_offsets: Vec::new(),
            neighbor_indices: Vec::new(),
            bin_min_size: 1.0,
            bin_size: [1.0; 3],
            bin_count: [1, 1, 1],
            last_build_pos: Vec::new(),
            last_build_radius: Vec::new(),
            steps_since_build: 0,
            last_build_total: 0,
            pbc_box: [0.0; 3],
            pbc_flags: [false; 3],
            bin_stencil: Vec::new(),
            bin_stencil_forward: Vec::new(),
            bin_stencil_nonself: Vec::new(),
            bin_stencil_self: false,
            bin_origin: [0.0; 3],
            bin_total_cells: 0,
            every: 0,
            check: true,
            ghost_cutoff: 0.0,
            cached_min_skin: f64::MAX,
            sort_every: 1000,
            sort_counter: 0,
            bin_atom_cell: Vec::new(),
            bin_count_arr: Vec::new(),
            bin_start: Vec::new(),
            bin_sorted_atoms: Vec::new(),
            bin_atom_sorted_idx: Vec::new(),
            bin_sorted_pos: Vec::new(),
            sort_cell: Vec::new(),
            sort_counts: Vec::new(),
            sort_perm: Vec::new(),
            sort_pos_scratch: Vec::new(),
            sort_radius_scratch: Vec::new(),
            sort_permutation_visited: Vec::new(),
            sorted_local_cell: Vec::new(),
            local_cells_valid: false,
            cached_uniform_cutoff_sq: None,
            cached_max_cutoff: 0.0,
            newton: true,
            distance_kernel: NeighborDistanceKernel::Scalar,
            has_built: false,
            bin_ghosts_before: Vec::new(),
            skip_pair_list: false,
            requested_ghost_cutoff: 0.0,
        }
    }

    /// Whether rebuilds fill the pair list, which [`SkipPairListPlugin`](super::SkipPairListPlugin) turns off.
    pub fn has_pair_list(&self) -> bool {
        !self.skip_pair_list
    }

    /// Panics if the pair list a caller is about to read is not being built.
    #[inline]
    #[track_caller]
    pub(super) fn assert_pair_list(&self) {
        assert!(
            self.has_pair_list(),
            "the neighbor pair list was read, but SkipPairListPlugin turned it off; declare \
             \"neighbor_list\" in Plugin::requires of the plugin that reads it"
        );
    }

    /// Whether the current step must rebuild because of `sort_every`.
    pub(super) fn sort_due(&self) -> bool {
        self.sort_every > 0 && self.sort_counter + 1 >= self.sort_every
    }
}

/// Returns an `nlocal`-length mask where `true` marks local atoms with at least one ghost neighbor (`j >= nlocal`).
///
/// # Panics
///
/// Panics if [`SkipPairListPlugin`](super::SkipPairListPlugin) turned the pair list off.
pub fn classify_boundary_atoms(neighbor: &Neighbor, nlocal: usize) -> Vec<bool> {
    neighbor.assert_pair_list();
    let off = &neighbor.neighbor_offsets;
    let idx = &neighbor.neighbor_indices;
    (0..nlocal)
        .map(|i| {
            let (s, e) = (off[i] as usize, off[i + 1] as usize);
            idx[s..e].iter().any(|&j| j as usize >= nlocal)
        })
        .collect()
}
