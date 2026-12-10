//! Spatial sorting and atom-permutation support for neighbor builds.

use grass_scheduler::prelude::*;

use super::grid::recompute_bins;
use super::{real_vec3, Neighbor};
use crate::{Atom, AtomDataRegistry, CommResource, CommState, Domain, ParticleStore};

/// Reorders local atoms by spatial bin for cache locality and applies the permutation to registered extension columns.
pub fn sort_atoms_by_bin(
    mut atoms: ResMut<Atom>,
    mut neighbor: ResMut<Neighbor>,
    comm: Res<CommResource>,
    registry: Res<AtomDataRegistry>,
    mut domain: ResMut<Domain>,
    mut comm_state: ResMut<CurrentState<CommState>>,
) {
    if domain.bounds_changed {
        recompute_bins(&mut neighbor, &domain, comm.size());
        domain.bounds_changed = false;
        comm_state.0 = CommState::FullRebuild;
    }

    // Increment before any early return so periodic_sort stays synchronized across MPI ranks.
    neighbor.sort_counter += 1;
    let periodic_sort = neighbor.sort_every > 0 && neighbor.sort_counter >= neighbor.sort_every;
    if periodic_sort {
        neighbor.sort_counter = 0;
    }

    let nlocal = atoms.nlocal as usize;
    neighbor.local_cells_valid = false;
    if nlocal == 0 || neighbor.bin_total_cells == 0 || nlocal > atoms.pos.len() {
        if periodic_sort {
            let global_did_sort = comm.all_reduce_sum_f64(0.0);
            if global_did_sort > 0.0 {
                neighbor.last_build_pos.clear();
                neighbor.last_build_radius.clear();
                neighbor.has_built = false;
                comm_state.0 = CommState::FullRebuild;
            }
        }
        return;
    }

    // Reordering invalidates ghost sendlists; only permute when `borders` will rebuild them.
    let full_rebuild = matches!(comm_state.0, CommState::FullRebuild);
    if !periodic_sort && !full_rebuild {
        return;
    }

    let inv_bsx = 1.0 / neighbor.bin_size[0];
    let inv_bsy = 1.0 / neighbor.bin_size[1];
    let inv_bsz = 1.0 / neighbor.bin_size[2];
    let nx = neighbor.bin_count[0];
    let ny = neighbor.bin_count[1];
    let nz = neighbor.bin_count[2];
    let total_cells = (nx * ny * nz) as usize;
    let [ox, oy, oz] = neighbor.bin_origin;

    let mut cell = std::mem::take(&mut neighbor.sort_cell);
    let mut counts = std::mem::take(&mut neighbor.sort_counts);
    let mut perm = std::mem::take(&mut neighbor.sort_perm);
    let mut pos_scratch = std::mem::take(&mut neighbor.sort_pos_scratch);
    let mut radius_scratch = std::mem::take(&mut neighbor.sort_radius_scratch);
    let mut sorted_local_cell = std::mem::take(&mut neighbor.sorted_local_cell);
    cell.clear();
    cell.resize(nlocal, 0u32);
    counts.clear();
    counts.resize(total_cells + 1, 0u32);
    perm.clear();
    perm.resize(nlocal, 0usize);

    let triclinic = domain.triclinic;
    for (cell_out, &pr) in cell.iter_mut().zip(&atoms.pos[..nlocal]) {
        let pf = real_vec3(pr);
        let p = if triclinic { domain.x2lamda(pf) } else { pf };
        let cx = (((p[0] - ox) * inv_bsx).floor() as i32).clamp(0, nx - 1);
        let cy = (((p[1] - oy) * inv_bsy).floor() as i32).clamp(0, ny - 1);
        let cz = (((p[2] - oz) * inv_bsz).floor() as i32).clamp(0, nz - 1);
        let c = (cx * ny * nz + cy * nz + cz) as u32;
        *cell_out = c;
        counts[c as usize + 1] += 1;
    }
    for c in 0..total_cells {
        counts[c + 1] += counts[c];
    }
    for (i, &c) in cell.iter().enumerate() {
        let c = c as usize;
        let slot = counts[c];
        perm[slot as usize] = i;
        counts[c] = slot + 1;
    }

    let already_sorted = perm.iter().enumerate().all(|(i, &p)| p == i);

    sorted_local_cell.clear();
    sorted_local_cell.extend(perm.iter().map(|&old_i| cell[old_i]));
    neighbor.local_cells_valid = true;

    if !already_sorted {
        ParticleStore::new(&mut atoms, &registry)
            .apply_permutation(&perm, &mut neighbor.sort_permutation_visited)
            .expect("spatial sorting found invalid particle columns");

        if neighbor.last_build_pos.len() >= nlocal {
            pos_scratch.clear();
            pos_scratch.extend_from_slice(&neighbor.last_build_pos[..nlocal]);
            for (new_i, &old_i) in perm.iter().enumerate() {
                neighbor.last_build_pos[new_i] = pos_scratch[old_i];
            }
        }
        if neighbor.last_build_radius.len() >= nlocal {
            radius_scratch.clear();
            radius_scratch.extend_from_slice(&neighbor.last_build_radius[..nlocal]);
            for (new_i, &old_i) in perm.iter().enumerate() {
                neighbor.last_build_radius[new_i] = radius_scratch[old_i];
            }
        }
    }

    neighbor.sort_cell = cell;
    neighbor.sort_counts = counts;
    neighbor.sort_perm = perm;
    neighbor.sort_pos_scratch = pos_scratch;
    neighbor.sort_radius_scratch = radius_scratch;
    neighbor.sorted_local_cell = sorted_local_cell;

    // Synchronize across MPI ranks: if any rank permuted, all ranks must run `borders`.
    if periodic_sort {
        let local_did_sort = if already_sorted { 0.0 } else { 1.0 };
        let global_did_sort = comm.all_reduce_sum_f64(local_did_sort);
        if global_did_sort > 0.0 {
            neighbor.last_build_pos.clear();
            neighbor.last_build_radius.clear();
            neighbor.has_built = false;
            comm_state.0 = CommState::FullRebuild;
        }
    }
}
