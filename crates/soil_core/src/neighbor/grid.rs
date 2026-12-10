//! Bin-grid and stencil construction.

use super::Neighbor;
use crate::Domain;

/// Updates bin dimensions, origin, row-major stencil offsets, and PBC box lengths on `neighbor`.
pub(super) fn compute_bin_grid(neighbor: &mut Neighbor, domain: &Domain, comm_size: i32) {
    let max_cutoff = neighbor.cached_max_cutoff;
    let required_bin = if comm_size > 1 {
        max_cutoff * 0.5
    } else {
        max_cutoff
    };
    let min_bin = neighbor.bin_min_size.max(required_bin);

    if domain.triclinic {
        compute_bin_grid_triclinic(neighbor, domain, max_cutoff, min_bin);
        return;
    }

    let xi = (domain.sub_length[0] / min_bin).floor().max(1.0) as i32;
    let yi = (domain.sub_length[1] / min_bin).floor().max(1.0) as i32;
    let zi = (domain.sub_length[2] / min_bin).floor().max(1.0) as i32;

    let actual_bin_size = [
        domain.sub_length[0] / xi as f64,
        domain.sub_length[1] / yi as f64,
        domain.sub_length[2] / zi as f64,
    ];

    let ghost_cut = domain.ghost_cutoff.max(max_cutoff);
    let stencil_range_x = (max_cutoff / actual_bin_size[0]).ceil() as i32;
    let stencil_range_y = (max_cutoff / actual_bin_size[1]).ceil() as i32;
    let stencil_range_z = (max_cutoff / actual_bin_size[2]).ceil() as i32;
    let sx = (ghost_cut / actual_bin_size[0]).ceil() as i32 + stencil_range_x;
    let sy = (ghost_cut / actual_bin_size[1]).ceil() as i32 + stencil_range_y;
    let sz = (ghost_cut / actual_bin_size[2]).ceil() as i32 + stencil_range_z;

    let nx = xi + 2 * sx;
    let ny = yi + 2 * sy;
    let nz = zi + 2 * sz;
    neighbor.bin_count = [nx, ny, nz];
    neighbor.bin_size = actual_bin_size;
    neighbor.bin_total_cells = (nx * ny * nz) as usize;
    neighbor.bin_origin = [
        domain.sub_domain_low[0] - actual_bin_size[0] * sx as f64,
        domain.sub_domain_low[1] - actual_bin_size[1] * sy as f64,
        domain.sub_domain_low[2] - actual_bin_size[2] * sz as f64,
    ];

    let cutoff_sq = max_cutoff * max_cutoff;
    neighbor.bin_stencil.clear();
    neighbor.bin_stencil_forward.clear();
    neighbor.bin_stencil_nonself.clear();
    neighbor.bin_stencil_self = false;
    for dx in -sx..=sx {
        for dy in -sy..=sy {
            for dz in -sz..=sz {
                let min_dx = (dx.unsigned_abs().saturating_sub(1)) as f64 * actual_bin_size[0];
                let min_dy = (dy.unsigned_abs().saturating_sub(1)) as f64 * actual_bin_size[1];
                let min_dz = (dz.unsigned_abs().saturating_sub(1)) as f64 * actual_bin_size[2];
                if min_dx * min_dx + min_dy * min_dy + min_dz * min_dz < cutoff_sq {
                    let offset = dx * ny * nz + dy * nz + dz;
                    neighbor.bin_stencil.push(offset);
                    if offset > 0 {
                        neighbor.bin_stencil_forward.push(offset);
                        neighbor.bin_stencil_nonself.push(offset);
                    } else if offset == 0 {
                        neighbor.bin_stencil_self = true;
                    } else {
                        neighbor.bin_stencil_nonself.push(offset);
                    }
                }
            }
        }
    }

    neighbor.pbc_box = [
        domain.boundaries_high[0] - domain.boundaries_low[0],
        domain.boundaries_high[1] - domain.boundaries_low[1],
        domain.boundaries_high[2] - domain.boundaries_low[2],
    ];
}

/// Builds a fractional (lamda) bin grid and tilt-aware conservative stencil for triclinic domains.
fn compute_bin_grid_triclinic(
    neighbor: &mut Neighbor,
    domain: &Domain,
    max_cutoff: f64,
    min_bin: f64,
) {
    let l = domain.size;
    let xy = domain.tilt[0];
    let sub_l = [
        domain.sub_lamda_high[0] - domain.sub_lamda_low[0],
        domain.sub_lamda_high[1] - domain.sub_lamda_low[1],
        domain.sub_lamda_high[2] - domain.sub_lamda_low[2],
    ];

    let ni = [
        (sub_l[0] * l[0] / min_bin).floor().max(1.0) as i32,
        (sub_l[1] * l[1] / min_bin).floor().max(1.0) as i32,
        (sub_l[2] * l[2] / min_bin).floor().max(1.0) as i32,
    ];
    let bl = [
        sub_l[0] / ni[0] as f64,
        sub_l[1] / ni[1] as f64,
        sub_l[2] / ni[2] as f64,
    ];
    let real_bin = [bl[0] * l[0], bl[1] * l[1], bl[2] * l[2]];

    let ghost_cut = domain.ghost_cutoff.max(max_cutoff);
    let stencil_range = [
        (max_cutoff / real_bin[0]).ceil() as i32,
        (max_cutoff / real_bin[1]).ceil() as i32,
        (max_cutoff / real_bin[2]).ceil() as i32,
    ];
    // Pad x ghost/stencil reach for triclinic tilt skew (|xy| <= 0.5 * Lx).
    let skew_x_bins = (xy.abs() / real_bin[0]).ceil() as i32;
    let sx = (ghost_cut / real_bin[0]).ceil() as i32 + stencil_range[0] + skew_x_bins;
    let sy = (ghost_cut / real_bin[1]).ceil() as i32 + stencil_range[1];
    let sz = (ghost_cut / real_bin[2]).ceil() as i32 + stencil_range[2];

    let nx = ni[0] + 2 * sx;
    let ny = ni[1] + 2 * sy;
    let nz = ni[2] + 2 * sz;
    neighbor.bin_count = [nx, ny, nz];
    neighbor.bin_size = bl;
    neighbor.bin_total_cells = (nx * ny * nz) as usize;
    neighbor.bin_origin = [
        domain.sub_lamda_low[0] - bl[0] * sx as f64,
        domain.sub_lamda_low[1] - bl[1] * sy as f64,
        domain.sub_lamda_low[2] - bl[2] * sz as f64,
    ];

    let cutoff_sq = max_cutoff * max_cutoff;
    neighbor.bin_stencil.clear();
    neighbor.bin_stencil_forward.clear();
    neighbor.bin_stencil_nonself.clear();
    neighbor.bin_stencil_self = false;
    for dx in -sx..=sx {
        for dy in -sy..=sy {
            for dz in -sz..=sz {
                let m1 = (dy.unsigned_abs().saturating_sub(1)) as f64 * bl[1];
                let m2 = (dz.unsigned_abs().saturating_sub(1)) as f64 * bl[2];
                let dyz_sq = (l[1] * m1) * (l[1] * m1) + (l[2] * m2) * (l[2] * m2);
                if dyz_sq >= cutoff_sq {
                    continue;
                }
                let budget = (cutoff_sq - dyz_sq).sqrt();
                // Conservative real-x interval over full per-cell lamda boxes; false positives are filtered later.
                let a_lo = l[0] * (dx as f64 - 1.0) * bl[0];
                let a_hi = l[0] * (dx as f64 + 1.0) * bl[0];
                let b1 = xy * (dy as f64 - 1.0) * bl[1];
                let b2 = xy * (dy as f64 + 1.0) * bl[1];
                let (b_lo, b_hi) = if b1 <= b2 { (b1, b2) } else { (b2, b1) };
                if a_hi + b_hi >= -budget && a_lo + b_lo <= budget {
                    let offset = dx * ny * nz + dy * nz + dz;
                    neighbor.bin_stencil.push(offset);
                    if offset > 0 {
                        neighbor.bin_stencil_forward.push(offset);
                        neighbor.bin_stencil_nonself.push(offset);
                    } else if offset == 0 {
                        neighbor.bin_stencil_self = true;
                    } else {
                        neighbor.bin_stencil_nonself.push(offset);
                    }
                }
            }
        }
    }

    neighbor.pbc_box = [l[0], l[1], l[2]];
}

/// Recomputes bin grid parameters after domain bounds change (e.g., shrink-wrap).
pub(super) fn recompute_bins(neighbor: &mut Neighbor, domain: &Domain, comm_size: i32) {
    if neighbor.cached_max_cutoff <= 0.0 {
        return;
    }
    compute_bin_grid(neighbor, domain, comm_size);
}
