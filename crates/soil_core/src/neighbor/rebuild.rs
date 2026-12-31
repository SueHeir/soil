//! Neighbor-list rebuild policy and displacement tracking.

use grass_scheduler::prelude::*;

use super::{real_to_f64, real_vec3, Neighbor};
use crate::{Atom, CommResource, CommState, CommTopology, Domain, Real};

/// Largest cutoff radius on any rank, 0 without particles.
pub(super) fn global_max_radius(radii: &[Real], comm: &CommResource) -> f64 {
    let local_max = radii.iter().map(|&r| real_to_f64(r)).fold(0.0, f64::max);
    -comm.all_reduce_min_f64(-local_max)
}

/// Widens the grid and halo before sorting and exchanging ghosts on a full rebuild.
pub(super) fn refresh_cutoff(
    atoms: Res<Atom>,
    mut neighbor: ResMut<Neighbor>,
    mut domain: ResMut<Domain>,
    comm: Res<CommResource>,
    topology: Option<ResMut<CommTopology>>,
) {
    let radius = global_max_radius(&atoms.cutoff_radius[..atoms.nlocal() as usize], &comm);
    if 2.0 * radius * neighbor.skin_fraction > neighbor.cached_max_cutoff {
        super::plugin::configure_grid(&mut neighbor, &mut domain, &comm, radius, false);
        // Borders must recalculate how many subdomains the wider halo spans.
        if let Some(mut topology) = topology {
            topology.maxneed = [0; 3];
        }
    }
}

/// Snapshots local positions and cutoff radii for displacement-based rebuild checks.
pub(super) fn save_build_positions(atoms: &Atom, neighbor: &mut Neighbor) {
    let nlocal = atoms.nlocal as usize;
    neighbor.last_build_pos.resize(nlocal, [0.0; 3]);
    neighbor.last_build_radius.resize(nlocal, 0.0);
    for ((dst_pos, dst_rad), (&src_pos, &src_rad)) in neighbor
        .last_build_pos
        .iter_mut()
        .zip(&mut neighbor.last_build_radius)
        .zip(
            atoms.pos[..nlocal]
                .iter()
                .zip(&atoms.cutoff_radius[..nlocal]),
        )
    {
        *dst_pos = real_vec3(src_pos);
        *dst_rad = real_to_f64(src_rad);
    }
    neighbor.last_build_total = atoms.len();
    neighbor.steps_since_build = 0;
    neighbor.has_built = true;

    let radius_range = |radii: &[Real]| {
        radii.iter().fold((f64::MAX, f64::MIN), |(mn, mx), &s| {
            let sf = real_to_f64(s);
            (mn.min(sf), mx.max(sf))
        })
    };
    let (local_min, local_max) = radius_range(&atoms.cutoff_radius[..nlocal]);
    let (ghost_min, ghost_max) = radius_range(&atoms.cutoff_radius[nlocal..]);
    neighbor.cached_min_skin = local_min;
    // A ghost of another size needs the per-pair cutoff even when all local atoms are equal.
    let (min_skin, max_skin) = (local_min.min(ghost_min), local_max.max(ghost_max));
    if (max_skin - min_skin).abs() < 1e-15 {
        let cutoff = 2.0 * min_skin * neighbor.skin_fraction;
        neighbor.cached_uniform_cutoff_sq = Some(cutoff * cutoff);
    } else {
        neighbor.cached_uniform_cutoff_sq = None;
    }
}

fn displacement_exceeded(atoms: &Atom, neighbor: &Neighbor) -> bool {
    let budget_fraction = (neighbor.skin_fraction - 1.0).max(0.0);
    let [bx, by, bz] = neighbor.pbc_box;
    let [px, py, pz] = neighbor.pbc_flags;
    let n = neighbor.last_build_pos.len();

    if px && py && pz {
        // Branchless minimum-image displacement for auto-vectorization.
        let ibx = 1.0 / bx;
        let iby = 1.0 / by;
        let ibz = 1.0 / bz;
        for (((&p, &q), &radius), &cur_radius) in atoms.pos[..n]
            .iter()
            .zip(&neighbor.last_build_pos[..n])
            .zip(&neighbor.last_build_radius[..n])
            .zip(&atoms.cutoff_radius[..n])
        {
            let mut dx = real_to_f64(p[0]) - q[0];
            let mut dy = real_to_f64(p[1]) - q[1];
            let mut dz = real_to_f64(p[2]) - q[2];
            dx -= bx * (dx * ibx).round();
            dy -= by * (dy * iby).round();
            dz -= bz * (dz * ibz).round();
            if (real_to_f64(cur_radius) - radius).abs() > 1e-15 {
                return true;
            }
            let budget = budget_fraction * radius;
            // Negated so that a non-finite position, whose displacement is NaN here, counts too.
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            if !(dx.mul_add(dx, dy.mul_add(dy, dz * dz)) <= budget * budget) {
                return true;
            }
        }
        return false;
    }

    let hbx = bx * 0.5;
    let hby = by * 0.5;
    let hbz = bz * 0.5;
    for (((&p, &q), &radius), &cur_radius) in atoms.pos[..n]
        .iter()
        .zip(&neighbor.last_build_pos[..n])
        .zip(&neighbor.last_build_radius[..n])
        .zip(&atoms.cutoff_radius[..n])
    {
        let mut dx = real_to_f64(p[0]) - q[0];
        let mut dy = real_to_f64(p[1]) - q[1];
        let mut dz = real_to_f64(p[2]) - q[2];
        if px {
            if dx > hbx {
                dx -= bx;
            } else if dx < -hbx {
                dx += bx;
            }
        }
        if py {
            if dy > hby {
                dy -= by;
            } else if dy < -hby {
                dy += by;
            }
        }
        if pz {
            if dz > hbz {
                dz -= bz;
            } else if dz < -hbz {
                dz += bz;
            }
        }
        if (real_to_f64(cur_radius) - radius).abs() > 1e-15 {
            return true;
        }
        let budget = budget_fraction * radius;
        // Negated for the same reason.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(dx * dx + dy * dy + dz * dz <= budget * budget) {
            return true;
        }
    }
    false
}

fn needs_rebuild(atoms: &Atom, neighbor: &Neighbor, comm_state: &CurrentState<CommState>) -> bool {
    let nlocal = atoms.nlocal as usize;
    if !neighbor.has_built
        || neighbor.last_build_pos.len() != nlocal
        || neighbor.last_build_radius.len() != nlocal
    {
        return true;
    }
    if comm_state.0 == CommState::FullRebuild {
        return true;
    }

    if neighbor.every == 0 {
        displacement_exceeded(atoms, neighbor)
    } else if neighbor.check {
        neighbor.steps_since_build >= neighbor.every || displacement_exceeded(atoms, neighbor)
    } else {
        neighbor.steps_since_build >= neighbor.every
    }
}

/// Switches every rank to `FullRebuild`, before [`pbc`](crate::pbc) and migration, if any rank's rebuild trigger fires.
pub fn decide_rebuild(
    atoms: Res<Atom>,
    mut neighbor: ResMut<Neighbor>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut comm_state: ResMut<CurrentState<CommState>>,
) {
    let needed = domain.bounds_changed
        || neighbor.sort_due()
        || needs_rebuild(&atoms, &neighbor, &comm_state);
    let local_needs = if needed { 1.0 } else { 0.0 };
    let global_needs = comm.all_reduce_sum_f64(local_needs);
    if global_needs > 0.0 {
        comm_state.0 = CommState::FullRebuild;
    } else {
        neighbor.steps_since_build += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::unnecessary_cast)]
    fn real(v: f64) -> Real {
        v as Real
    }

    fn atom_with_radii(radii: &[f64]) -> Atom {
        let mut atoms = Atom::new();
        for (i, &r) in radii.iter().enumerate() {
            atoms.push_test_atom(i as u32, [i as f64, 0.0, 0.0], r, 1.0);
        }
        atoms.nlocal = radii.len() as u32;
        atoms.natoms = radii.len() as u64;
        atoms
    }

    #[test]
    fn polydisperse_displacement_budget_is_per_atom_radius() {
        let mut atoms = atom_with_radii(&[0.1, 1.0]);
        let mut neighbor = Neighbor::new();
        neighbor.skin_fraction = 1.5;
        save_build_positions(&atoms, &mut neighbor);

        atoms.pos[1][0] += real(0.20);
        assert!(
            !displacement_exceeded(&atoms, &neighbor),
            "large atom should not rebuild at the small atom's displacement budget"
        );

        atoms.pos[0][0] += real(0.051);
        assert!(
            displacement_exceeded(&atoms, &neighbor),
            "small atom should still rebuild when its own budget is exceeded"
        );
    }

    #[test]
    fn radius_change_forces_rebuild() {
        let mut atoms = atom_with_radii(&[0.5]);
        let mut neighbor = Neighbor::new();
        neighbor.skin_fraction = 1.2;
        save_build_positions(&atoms, &mut neighbor);

        atoms.cutoff_radius[0] = real(0.6);
        assert!(displacement_exceeded(&atoms, &neighbor));
    }

    #[test]
    fn rebuild_policy_keeps_large_atom_valid_without_early_rebuild() {
        let mut atoms = atom_with_radii(&[0.1, 1.0]);
        let mut neighbor = Neighbor::new();
        neighbor.skin_fraction = 1.5;
        save_build_positions(&atoms, &mut neighbor);
        atoms.pos[1][0] += real(0.20);

        let state = CurrentState(CommState::CommunicateOnly);
        assert!(!needs_rebuild(&atoms, &neighbor, &state));
    }

    #[test]
    fn empty_rank_rebuilds_only_before_first_build_or_atom_arrival() {
        let mut atoms = atom_with_radii(&[]);
        let mut neighbor = Neighbor::new();
        let state = CurrentState(CommState::CommunicateOnly);

        assert!(
            needs_rebuild(&atoms, &neighbor, &state),
            "never-built empty rank must trigger initial build"
        );

        save_build_positions(&atoms, &mut neighbor);
        assert!(
            !needs_rebuild(&atoms, &neighbor, &state),
            "empty rank must not force FullRebuild on every step after building"
        );

        atoms.push_test_atom(0, [0.0, 0.0, 0.0], 0.5, 1.0);
        atoms.nlocal = 1;
        atoms.natoms = 1;
        assert!(
            needs_rebuild(&atoms, &neighbor, &state),
            "atom arrival on previously empty rank must trigger rebuild"
        );
    }

    #[test]
    fn displacement_exceeded_full_pbc_branchless_wraps_and_triggers() {
        let mut atoms = atom_with_radii(&[0.5, 0.5]);
        atoms.pos[0] = [real(0.05), real(9.95), real(0.05)];
        atoms.pos[1] = [real(5.0), real(5.0), real(5.0)];
        let mut neighbor = Neighbor::new();
        neighbor.skin_fraction = 1.4;
        neighbor.pbc_box = [10.0, 10.0, 10.0];
        neighbor.pbc_flags = [true, true, true];
        save_build_positions(&atoms, &mut neighbor);

        atoms.pos[0] = [real(9.95), real(0.05), real(9.95)];
        assert!(!displacement_exceeded(&atoms, &neighbor));

        atoms.pos[0] = [real(9.80), real(0.05), real(9.95)];
        assert!(displacement_exceeded(&atoms, &neighbor));

        atoms.pos[0] = [real(0.05), real(9.95), real(0.05)];
        atoms.cutoff_radius[1] = real(0.55);
        assert!(displacement_exceeded(&atoms, &neighbor));
    }

    #[test]
    fn displacement_exceeded_partial_pbc_wraps_periodic_axes_only() {
        let mut atoms = atom_with_radii(&[0.5, 0.5]);
        atoms.pos[0] = [real(0.05), real(0.05), real(9.95)];
        atoms.pos[1] = [real(9.95), real(9.95), real(0.05)];
        let mut neighbor = Neighbor::new();
        neighbor.skin_fraction = 1.4;
        neighbor.pbc_box = [10.0, 10.0, 10.0];
        neighbor.pbc_flags = [true, false, true];
        save_build_positions(&atoms, &mut neighbor);

        atoms.pos[0] = [real(9.95), real(0.08), real(0.05)];
        atoms.pos[1] = [real(0.05), real(9.92), real(9.95)];
        assert!(!displacement_exceeded(&atoms, &neighbor));

        atoms.pos[0][1] = real(9.95);
        assert!(displacement_exceeded(&atoms, &neighbor));

        atoms.pos[0] = [real(0.05), real(0.05), real(9.95)];
        atoms.pos[1] = [real(9.95), real(9.95), real(0.05)];
        neighbor.pbc_flags = [false, true, false];
        atoms.pos[0][1] = real(9.95);
        atoms.pos[1][1] = real(0.05);
        assert!(!displacement_exceeded(&atoms, &neighbor));
    }
}
