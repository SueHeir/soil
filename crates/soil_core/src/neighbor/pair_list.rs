//! Bin-based CSR neighbor-list construction and distance filters.

use std::ops::Range;

use grass_scheduler::prelude::*;

use super::rebuild::save_build_positions;
use super::{real_to_f64, real_vec3, Neighbor};
use crate::precision::Real;
use crate::{Atom, CommState, Domain};

struct NeighborIndexWriter {
    ptr: *mut u32,
    cap: usize,
    len: usize,
}

impl NeighborIndexWriter {
    fn new(ptr: *mut u32, cap: usize) -> Self {
        Self { ptr, cap, len: 0 }
    }

    /// Appends `value` to the pre-reserved buffer.
    ///
    /// # Safety
    ///
    /// Caller must ensure `self.len < self.cap` and `self.ptr` points to a valid
    /// allocation of at least `self.cap` elements.
    #[inline(always)]
    unsafe fn push(&mut self, value: u32) {
        debug_assert!(self.len < self.cap);
        // SAFETY: caller guarantees `self.len < self.cap` within the backing Vec allocation.
        *self.ptr.add(self.len) = value;
        self.len += 1;
    }

    /// Drops the entries from `first` on that `keep` rejects, preserving order.
    ///
    /// # Safety
    ///
    /// Caller must ensure `first <= self.len` and that `self.ptr` still points to the
    /// allocation holding the pushed entries.
    unsafe fn retain_from(&mut self, first: usize, keep: impl Fn(u32) -> bool) {
        debug_assert!(first <= self.len);
        // SAFETY: `push` initialized `first..self.len` inside the allocation behind `self.ptr`.
        let tail = std::slice::from_raw_parts_mut(self.ptr.add(first), self.len - first);
        let mut kept = 0;
        for m in 0..tail.len() {
            if keep(tail[m]) {
                tail[kept] = tail[m];
                kept += 1;
            }
        }
        self.len = first + kept;
    }
}

struct SortedBins<'a> {
    pos: &'a [[f64; 3]],
    atoms: &'a [u32],
}

#[derive(Clone, Copy)]
struct PolydisperseQuery {
    pi: [f64; 3],
    si: f64,
    skin_fraction_sq: f64,
}

#[inline(always)]
unsafe fn append_uniform_range_scalar(
    range: Range<usize>,
    pi: [f64; 3],
    bins: &SortedBins<'_>,
    cutoff_sq: f64,
    writer: &mut NeighborIndexWriter,
) {
    if range.start >= range.end {
        return;
    }
    for (&pj, &atom_j) in bins.pos[range.clone()].iter().zip(&bins.atoms[range]) {
        let dx = pj[0] - pi[0];
        let dy = pj[1] - pi[1];
        let dz = pj[2] - pi[2];
        let r2 = dx.mul_add(dx, dy.mul_add(dy, dz * dz));
        if r2 < cutoff_sq {
            // SAFETY: caller pre-reserved capacity for all candidates in `range`.
            writer.push(atom_j);
        }
    }
}

/// # Safety
///
/// Caller must ensure AVX2 is supported, `range.end <= bins.pos.len() == bins.atoms.len()`,
/// and `writer` has remaining capacity for `range.len()` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn append_uniform_range_avx2(
    range: Range<usize>,
    pi: [f64; 3],
    bins: &SortedBins<'_>,
    cutoff_sq: f64,
    writer: &mut NeighborIndexWriter,
) {
    use std::arch::x86_64::*;

    debug_assert!(range.end <= bins.pos.len() && range.end <= bins.atoms.len());
    let px = _mm256_set1_pd(pi[0]);
    let py = _mm256_set1_pd(pi[1]);
    let pz = _mm256_set1_pd(pi[2]);
    let cutoff = _mm256_set1_pd(cutoff_sq);
    let mut m = range.start;
    while m + 4 <= range.end {
        // SAFETY: `m + 4 <= range.end <= bins.pos.len()`.
        let p0 = *bins.pos.get_unchecked(m);
        let p1 = *bins.pos.get_unchecked(m + 1);
        let p2 = *bins.pos.get_unchecked(m + 2);
        let p3 = *bins.pos.get_unchecked(m + 3);
        let x = _mm256_set_pd(p3[0], p2[0], p1[0], p0[0]);
        let y = _mm256_set_pd(p3[1], p2[1], p1[1], p0[1]);
        let z = _mm256_set_pd(p3[2], p2[2], p1[2], p0[2]);
        let dx = _mm256_sub_pd(x, px);
        let dy = _mm256_sub_pd(y, py);
        let dz = _mm256_sub_pd(z, pz);
        let r2 = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
            _mm256_mul_pd(dz, dz),
        );
        let mask = _mm256_movemask_pd(_mm256_cmp_pd(r2, cutoff, _CMP_LT_OQ));
        for lane in 0..4 {
            if (mask & (1 << lane)) != 0 {
                // SAFETY: `m + lane < m + 4 <= bins.atoms.len()` and `writer` has capacity.
                writer.push(*bins.atoms.get_unchecked(m + lane));
            }
        }
        m += 4;
    }
    append_uniform_range_scalar(m..range.end, pi, bins, cutoff_sq, writer);
}

#[inline(always)]
unsafe fn append_uniform_range(
    range: Range<usize>,
    pi: [f64; 3],
    bins: &SortedBins<'_>,
    cutoff_sq: f64,
    use_simd: bool,
    writer: &mut NeighborIndexWriter,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd {
            append_uniform_range_avx2(range, pi, bins, cutoff_sq, writer);
            return;
        }
    }
    let _ = use_simd;
    append_uniform_range_scalar(range, pi, bins, cutoff_sq, writer);
}

#[inline(always)]
unsafe fn append_polydisperse_range_scalar(
    range: Range<usize>,
    query: PolydisperseQuery,
    bins: &SortedBins<'_>,
    cutoff_radius: &[Real],
    writer: &mut NeighborIndexWriter,
) {
    if range.start >= range.end {
        return;
    }
    for (&pj, &atom_j) in bins.pos[range.clone()].iter().zip(&bins.atoms[range]) {
        let j = atom_j as usize;
        let dx = pj[0] - query.pi[0];
        let dy = pj[1] - query.pi[1];
        let dz = pj[2] - query.pi[2];
        let r2 = dx.mul_add(dx, dy.mul_add(dy, dz * dz));
        let sum_skin = query.si + real_to_f64(cutoff_radius[j]);
        if r2 < sum_skin * sum_skin * query.skin_fraction_sq {
            // SAFETY: caller pre-reserved capacity for all candidates in `range`.
            writer.push(atom_j);
        }
    }
}

/// # Safety
///
/// Caller must ensure AVX2 is supported, `range.end <= bins.pos.len() == bins.atoms.len()`,
/// every `bins.atoms[m] < cutoff_radius.len()`, and `writer` has remaining capacity for
/// `range.len()` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn append_polydisperse_range_avx2(
    range: Range<usize>,
    query: PolydisperseQuery,
    bins: &SortedBins<'_>,
    cutoff_radius: &[Real],
    writer: &mut NeighborIndexWriter,
) {
    use std::arch::x86_64::*;

    debug_assert!(range.end <= bins.pos.len() && range.end <= bins.atoms.len());
    let px = _mm256_set1_pd(query.pi[0]);
    let py = _mm256_set1_pd(query.pi[1]);
    let pz = _mm256_set1_pd(query.pi[2]);
    let si = _mm256_set1_pd(query.si);
    let skin = _mm256_set1_pd(query.skin_fraction_sq);
    let mut m = range.start;
    while m + 4 <= range.end {
        // SAFETY: `m + 4 <= range.end <= bins.pos.len() == bins.atoms.len()`.
        let p0 = *bins.pos.get_unchecked(m);
        let p1 = *bins.pos.get_unchecked(m + 1);
        let p2 = *bins.pos.get_unchecked(m + 2);
        let p3 = *bins.pos.get_unchecked(m + 3);
        let j0 = *bins.atoms.get_unchecked(m) as usize;
        let j1 = *bins.atoms.get_unchecked(m + 1) as usize;
        let j2 = *bins.atoms.get_unchecked(m + 2) as usize;
        let j3 = *bins.atoms.get_unchecked(m + 3) as usize;
        let x = _mm256_set_pd(p3[0], p2[0], p1[0], p0[0]);
        let y = _mm256_set_pd(p3[1], p2[1], p1[1], p0[1]);
        let z = _mm256_set_pd(p3[2], p2[2], p1[2], p0[2]);
        // SAFETY: caller guarantees every atom index in `bins.atoms` is `< cutoff_radius.len()`.
        let sj = _mm256_set_pd(
            real_to_f64(*cutoff_radius.get_unchecked(j3)),
            real_to_f64(*cutoff_radius.get_unchecked(j2)),
            real_to_f64(*cutoff_radius.get_unchecked(j1)),
            real_to_f64(*cutoff_radius.get_unchecked(j0)),
        );
        let dx = _mm256_sub_pd(x, px);
        let dy = _mm256_sub_pd(y, py);
        let dz = _mm256_sub_pd(z, pz);
        let r2 = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
            _mm256_mul_pd(dz, dz),
        );
        let sum = _mm256_add_pd(si, sj);
        let cutoff = _mm256_mul_pd(_mm256_mul_pd(sum, sum), skin);
        let mask = _mm256_movemask_pd(_mm256_cmp_pd(r2, cutoff, _CMP_LT_OQ));
        for lane in 0..4 {
            if (mask & (1 << lane)) != 0 {
                // SAFETY: `m + lane < m + 4 <= bins.atoms.len()` and `writer` has capacity.
                writer.push(*bins.atoms.get_unchecked(m + lane));
            }
        }
        m += 4;
    }
    append_polydisperse_range_scalar(m..range.end, query, bins, cutoff_radius, writer);
}

#[inline(always)]
unsafe fn append_polydisperse_range(
    range: Range<usize>,
    query: PolydisperseQuery,
    bins: &SortedBins<'_>,
    cutoff_radius: &[Real],
    use_simd: bool,
    writer: &mut NeighborIndexWriter,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd {
            append_polydisperse_range_avx2(range, query, bins, cutoff_radius, writer);
            return;
        }
    }
    let _ = use_simd;
    append_polydisperse_range_scalar(range, query, bins, cutoff_radius, writer);
}

#[inline(always)]
fn stencil_cell(my_cell: usize, offset: i32, total_cells: usize) -> Option<usize> {
    my_cell
        .checked_add_signed(offset as isize)
        .filter(|&c| c < total_cells)
}

/// Whether local atom `i` keeps candidate `j` in a half list.
///
/// If `j` is a ghost, the rank holding it as a local atom evaluates this with the roles swapped
/// and gets the opposite answer, wherever the two atoms lie.
#[inline(always)]
fn lists_pair(atoms: &Atom, i: usize, j: usize) -> bool {
    if j < atoms.nlocal as usize {
        return true;
    }
    let (tag_i, tag_j) = (atoms.tag[i], atoms.tag[j]);
    if tag_i != tag_j {
        // Alternating by parity spreads the pairs over both sides of a face.
        return (tag_i < tag_j) == ((tag_i ^ tag_j) & 1 == 1);
    }
    // An atom's own images come in opposite pairs, unshifted axes being bitwise equal.
    let ([xi, yi, zi], [xj, yj, zj]) = (atoms.pos[i], atoms.pos[j]);
    (zi, yi, xi) < (zj, yj, xj)
}

/// Merges ascending stencil offsets into inclusive runs, whose cells hold contiguous sorted atoms.
fn stencil_runs(stencil: &[i32]) -> Vec<(i32, i32)> {
    let mut runs: Vec<(i32, i32)> = Vec::new();
    for &offset in stencil {
        match runs.last_mut() {
            Some((_, last)) if *last + 1 == offset => *last = offset,
            _ => runs.push((offset, offset)),
        }
    }
    runs
}

/// Bins as searched by a half-list row.
struct HalfStencil<'a> {
    runs: &'a [(i32, i32)],
    bin_start: &'a [u32],
    /// Number of ghosts in all lower cells.
    ghosts_before: &'a [u32],
}

impl HalfStencil<'_> {
    /// Visits the candidates of the local atom at `self_pos` in `cell`: all atoms sorted after
    /// it, but only ghosts from lower cells, where a local atom lists the pair itself.
    #[inline(always)]
    fn for_each_range(&self, cell: usize, self_pos: usize, mut visit: impl FnMut(Range<usize>)) {
        let last_cell = self.bin_start.len() as i64 - 2;
        let my_cell = cell as i64;
        for &(first, last) in self.runs {
            let first = (my_cell + i64::from(first)).max(0);
            let last = (my_cell + i64::from(last)).min(last_cell);
            if first > last {
                continue;
            }
            if last >= my_cell {
                let start = if first > my_cell {
                    self.bin_start[first as usize] as usize
                } else {
                    self_pos + 1
                };
                visit(start..self.bin_start[last as usize + 1] as usize);
            }
            let lower = first as usize..(last + 1).min(my_cell).max(first) as usize;
            if self.ghosts_before[lower.start] == self.ghosts_before[lower.end] {
                continue;
            }
            for c in lower {
                let ghosts = self.ghosts_before[c + 1] - self.ghosts_before[c];
                if ghosts > 0 {
                    // Counting sort puts the ghosts of a cell, which have the highest indices, last.
                    let end = self.bin_start[c + 1];
                    visit((end - ghosts) as usize..end as usize);
                }
            }
        }
    }
}

/// Bins all atoms and builds the CSR neighbor list from the bins, unless the list is turned off.
pub fn bin_neighbor_list(
    atoms: Res<Atom>,
    mut neighbor: ResMut<Neighbor>,
    mut comm_state: ResMut<CurrentState<CommState>>,
    domain: Res<Domain>,
) {
    let nlocal = atoms.nlocal as usize;
    let total = atoms.len();
    let triclinic = domain.triclinic;

    comm_state.0 = CommState::CommunicateOnly;
    save_build_positions(&atoms, &mut neighbor);

    let nx = neighbor.bin_count[0];
    let ny = neighbor.bin_count[1];
    let nz = neighbor.bin_count[2];
    let total_cells = neighbor.bin_total_cells;
    let grid_cells = (nx.max(0) as usize)
        .saturating_mul(ny.max(0) as usize)
        .saturating_mul(nz.max(0) as usize);
    if nx <= 0 || ny <= 0 || nz <= 0 || total_cells == 0 || total_cells < grid_cells {
        neighbor.neighbor_offsets.clear();
        if neighbor.has_pair_list() {
            neighbor.neighbor_offsets.resize(nlocal + 1, 0);
        }
        neighbor.neighbor_indices.clear();
        neighbor.local_cells_valid = false;
        return;
    }

    let inv_bsx = 1.0 / neighbor.bin_size[0];
    let inv_bsy = 1.0 / neighbor.bin_size[1];
    let inv_bsz = 1.0 / neighbor.bin_size[2];
    let bin_ox = neighbor.bin_origin[0];
    let bin_oy = neighbor.bin_origin[1];
    let bin_oz = neighbor.bin_origin[2];

    let mut atom_cell = std::mem::take(&mut neighbor.bin_atom_cell);
    atom_cell.clear();
    atom_cell.resize(total, 0u32);
    let mut bin_count_arr = std::mem::take(&mut neighbor.bin_count_arr);
    bin_count_arr.clear();
    bin_count_arr.resize(total_cells, 0u32);

    let reuse_local = neighbor.local_cells_valid
        && neighbor.sorted_local_cell.len() == nlocal
        && neighbor
            .sorted_local_cell
            .iter()
            .all(|&c| (c as usize) < total_cells);
    let sorted_local_cell = std::mem::take(&mut neighbor.sorted_local_cell);
    let ghost_start = if reuse_local {
        atom_cell[..nlocal].copy_from_slice(&sorted_local_cell);
        for &c in &sorted_local_cell {
            bin_count_arr[c as usize] += 1;
        }
        nlocal
    } else {
        0
    };
    for (cell_out, &pi_real) in atom_cell[ghost_start..total]
        .iter_mut()
        .zip(&atoms.pos[ghost_start..total])
    {
        let pi_f = real_vec3(pi_real);
        let pi = if triclinic {
            domain.x2lamda(pi_f)
        } else {
            pi_f
        };
        let cx = (((pi[0] - bin_ox) * inv_bsx).floor() as i32).clamp(0, nx - 1);
        let cy = (((pi[1] - bin_oy) * inv_bsy).floor() as i32).clamp(0, ny - 1);
        let cz = (((pi[2] - bin_oz) * inv_bsz).floor() as i32).clamp(0, nz - 1);
        let cell = (cx * ny * nz + cy * nz + cz) as u32;
        *cell_out = cell;
        bin_count_arr[cell as usize] += 1;
    }
    neighbor.sorted_local_cell = sorted_local_cell;
    neighbor.local_cells_valid = false;

    let mut bin_start = std::mem::take(&mut neighbor.bin_start);
    bin_start.clear();
    bin_start.resize(total_cells + 1, 0u32);
    for c in 0..total_cells {
        bin_start[c + 1] = bin_start[c] + bin_count_arr[c];
    }

    let mut sorted_atoms = std::mem::take(&mut neighbor.bin_sorted_atoms);
    sorted_atoms.clear();
    sorted_atoms.resize(total, 0u32);
    let mut atom_sorted_idx = std::mem::take(&mut neighbor.bin_atom_sorted_idx);
    atom_sorted_idx.clear();
    atom_sorted_idx.resize(total, 0u32);
    bin_count_arr[..total_cells].copy_from_slice(&bin_start[..total_cells]);
    for i in 0..total {
        let c = atom_cell[i] as usize;
        let pos = bin_count_arr[c];
        sorted_atoms[pos as usize] = i as u32;
        atom_sorted_idx[i] = pos;
        bin_count_arr[c] = pos + 1;
    }

    let mut sorted_pos = std::mem::take(&mut neighbor.bin_sorted_pos);
    sorted_pos.clear();
    sorted_pos.resize(total, [0.0; 3]);
    for (pos_out, &atom_idx) in sorted_pos.iter_mut().zip(&sorted_atoms) {
        let p = atoms.pos[atom_idx as usize];
        *pos_out = real_vec3(p);
    }

    if !neighbor.has_pair_list() {
        neighbor.neighbor_offsets.clear();
        neighbor.neighbor_indices.clear();
        neighbor.bin_atom_cell = atom_cell;
        neighbor.bin_count_arr = bin_count_arr;
        neighbor.bin_start = bin_start;
        neighbor.bin_sorted_atoms = sorted_atoms;
        neighbor.bin_atom_sorted_idx = atom_sorted_idx;
        neighbor.bin_sorted_pos = sorted_pos;
        return;
    }

    let has_self = neighbor.bin_stencil_self;
    let skin_fraction = neighbor.skin_fraction;
    let uniform_cutoff_sq = neighbor.cached_uniform_cutoff_sq;
    let newton = neighbor.newton;
    let stencil_full = std::mem::take(&mut neighbor.bin_stencil);
    let stencil_nonself = std::mem::take(&mut neighbor.bin_stencil_nonself);
    let mut ghosts_before = std::mem::take(&mut neighbor.bin_ghosts_before);
    let mut runs = Vec::new();
    if newton {
        ghosts_before.clear();
        ghosts_before.resize(total_cells + 1, 0u32);
        for &c in &atom_cell[nlocal..] {
            ghosts_before[c as usize + 1] += 1;
        }
        for c in 0..total_cells {
            ghosts_before[c + 1] += ghosts_before[c];
        }
        runs = stencil_runs(&stencil_full);
    }
    let half_stencil = HalfStencil {
        runs: &runs,
        bin_start: &bin_start,
        ghosts_before: &ghosts_before,
    };

    let prev_count = neighbor.neighbor_indices.len();
    let mut offsets = std::mem::take(&mut neighbor.neighbor_offsets);
    let mut indices = std::mem::take(&mut neighbor.neighbor_indices);
    offsets.clear();
    indices.clear();
    offsets.reserve(nlocal + 1);
    let indices_cap = (prev_count + prev_count / 4).max(nlocal * 40);
    indices.reserve(indices_cap);
    let mut cap = indices.capacity();

    // Reserve upper bound on accepted pairs so inner loops write without reallocation checks.
    let mut candidate_capacity = 0usize;
    for i in 0..nlocal {
        let my_cell = atom_cell[i] as usize;
        if newton {
            half_stencil.for_each_range(my_cell, atom_sorted_idx[i] as usize, |range| {
                candidate_capacity += range.len();
            });
            continue;
        }
        if has_self {
            candidate_capacity += (bin_start[my_cell + 1] - bin_start[my_cell]) as usize;
        }
        for &offset in &stencil_nonself {
            let Some(c) = stencil_cell(my_cell, offset, total_cells) else {
                continue;
            };
            candidate_capacity += (bin_start[c + 1] - bin_start[c]) as usize;
        }
    }
    if candidate_capacity > cap {
        indices.reserve(candidate_capacity);
        cap = indices.capacity();
    }

    let mut writer = NeighborIndexWriter::new(indices.as_mut_ptr(), cap);
    let use_simd = neighbor.distance_kernel.simd_available();
    let bins = SortedBins {
        pos: &sorted_pos,
        atoms: &sorted_atoms,
    };

    if let Some(cutoff_sq) = uniform_cutoff_sq {
        for i in 0..nlocal {
            offsets.push(writer.len as u32);
            let my_cell = atom_cell[i] as usize;
            let self_pos = atom_sorted_idx[i] as usize;
            let pi = sorted_pos[self_pos];

            if newton {
                let row_start = writer.len;
                half_stencil.for_each_range(my_cell, self_pos, |range| {
                    // SAFETY: `range` lies within `0..total == bins.pos.len()`, `writer` capacity
                    // covers all candidates, and `use_simd` was runtime-checked.
                    unsafe {
                        append_uniform_range(range, pi, &bins, cutoff_sq, use_simd, &mut writer);
                    }
                });
                // SAFETY: `row_start` is an earlier length of `writer`, whose buffer is still `indices`.
                unsafe { writer.retain_from(row_start, |j| lists_pair(&atoms, i, j as usize)) };
                continue;
            }

            if has_self {
                let cell_start = bin_start[my_cell] as usize;
                let end = bin_start[my_cell + 1] as usize;
                // SAFETY: `cell_start <= self_pos < end <= total == bins.pos.len()`, `writer`
                // capacity covers all candidates, and `use_simd` was runtime-checked.
                unsafe {
                    append_uniform_range(
                        cell_start..self_pos,
                        pi,
                        &bins,
                        cutoff_sq,
                        use_simd,
                        &mut writer,
                    );
                    append_uniform_range(
                        (self_pos + 1)..end,
                        pi,
                        &bins,
                        cutoff_sq,
                        use_simd,
                        &mut writer,
                    );
                }
            }

            for &offset in &stencil_nonself {
                let Some(c) = stencil_cell(my_cell, offset, total_cells) else {
                    continue;
                };
                let start = bin_start[c] as usize;
                let end = bin_start[c + 1] as usize;
                // SAFETY: `start <= end <= total == bins.pos.len()`, `writer` capacity covers
                // all candidates, and `use_simd` was runtime-checked.
                unsafe {
                    append_uniform_range(start..end, pi, &bins, cutoff_sq, use_simd, &mut writer);
                }
            }
        }
    } else {
        assert!(
            atoms.cutoff_radius.len() >= total,
            "atoms.cutoff_radius len {} < atom count {}",
            atoms.cutoff_radius.len(),
            total
        );
        let skin_fraction_sq = skin_fraction * skin_fraction;
        for i in 0..nlocal {
            offsets.push(writer.len as u32);
            let my_cell = atom_cell[i] as usize;
            let self_pos = atom_sorted_idx[i] as usize;
            let query = PolydisperseQuery {
                pi: sorted_pos[self_pos],
                si: real_to_f64(atoms.cutoff_radius[i]),
                skin_fraction_sq,
            };
            let radii = &atoms.cutoff_radius;

            if newton {
                let row_start = writer.len;
                half_stencil.for_each_range(my_cell, self_pos, |range| {
                    // SAFETY: `range` lies within `0..total == bins.pos.len()`, every
                    // `bins.atoms[m] < total <= radii.len()`, `writer` capacity covers all
                    // candidates, and `use_simd` was runtime-checked.
                    unsafe {
                        append_polydisperse_range(
                            range,
                            query,
                            &bins,
                            radii,
                            use_simd,
                            &mut writer,
                        );
                    }
                });
                // SAFETY: `row_start` is an earlier length of `writer`, whose buffer is still `indices`.
                unsafe { writer.retain_from(row_start, |j| lists_pair(&atoms, i, j as usize)) };
                continue;
            }

            if has_self {
                let cell_start = bin_start[my_cell] as usize;
                let end = bin_start[my_cell + 1] as usize;
                // SAFETY: `cell_start <= self_pos < end <= total == bins.pos.len()`, every
                // `bins.atoms[m] < total <= radii.len()`, `writer` capacity covers all
                // candidates, and `use_simd` was runtime-checked.
                unsafe {
                    append_polydisperse_range(
                        cell_start..self_pos,
                        query,
                        &bins,
                        radii,
                        use_simd,
                        &mut writer,
                    );
                    append_polydisperse_range(
                        (self_pos + 1)..end,
                        query,
                        &bins,
                        radii,
                        use_simd,
                        &mut writer,
                    );
                }
            }

            for &offset in &stencil_nonself {
                let Some(c) = stencil_cell(my_cell, offset, total_cells) else {
                    continue;
                };
                let start = bin_start[c] as usize;
                let end = bin_start[c + 1] as usize;
                // SAFETY: `start <= end <= total == bins.pos.len()`, every `bins.atoms[m] < total
                // <= atoms.cutoff_radius.len()`, `writer` capacity covers all candidates, and
                // `use_simd` was runtime-checked.
                unsafe {
                    append_polydisperse_range(
                        start..end,
                        query,
                        &bins,
                        &atoms.cutoff_radius,
                        use_simd,
                        &mut writer,
                    );
                }
            }
        }
    }

    let nidx = writer.len;
    // SAFETY: `writer` initialized `0..nidx` and `nidx <= candidate_capacity <= indices.capacity()`.
    unsafe { indices.set_len(nidx) };
    offsets.push(nidx as u32);

    neighbor.neighbor_offsets = offsets;
    neighbor.neighbor_indices = indices;
    neighbor.bin_stencil = stencil_full;
    neighbor.bin_stencil_nonself = stencil_nonself;
    neighbor.bin_atom_cell = atom_cell;
    neighbor.bin_count_arr = bin_count_arr;
    neighbor.bin_start = bin_start;
    neighbor.bin_ghosts_before = ghosts_before;
    neighbor.bin_sorted_atoms = sorted_atoms;
    neighbor.bin_atom_sorted_idx = atom_sorted_idx;
    neighbor.bin_sorted_pos = sorted_pos;
}
