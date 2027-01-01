//! Read-only ownership queries for Cartesian particle decompositions.

use crate::domain::{even_borders, in_borders};

/// Global directory mapping a point to its SOIL role-rank owner, for a straight box whose ranks are
/// equally wide, as without load balancing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParticlePartitionDirectory {
    bounds_low: [f64; 3],
    bounds_high: [f64; 3],
    decomposition: [i32; 3],
}

impl ParticlePartitionDirectory {
    /// Construct a directory for global bounds and `[px, py, pz]` ranks.
    pub fn new(
        bounds_low: [f64; 3],
        bounds_high: [f64; 3],
        decomposition: [i32; 3],
    ) -> Result<Self, &'static str> {
        if decomposition.iter().any(|&n| n <= 0) {
            return Err("particle decomposition entries must be positive");
        }
        if (0..3).any(|axis| !bounds_low[axis].is_finite() || !bounds_high[axis].is_finite()) {
            return Err("particle partition bounds must be finite");
        }
        if (0..3).any(|axis| bounds_high[axis] <= bounds_low[axis]) {
            return Err("particle partition bounds must have positive extent");
        }
        Ok(Self {
            bounds_low,
            bounds_high,
            decomposition,
        })
    }

    /// Return the role-local rank owning `point`, or `None` if outside the domain or non-finite.
    ///
    /// The owner is the rank whose [`Domain::owns`](crate::Domain::owns) holds: borders belong to the
    /// upper rank, and a point at an upper face of the box has no owner until it is wrapped.
    pub fn owner_rank(&self, point: [f64; 3]) -> Option<i32> {
        let mut cell = [0_i32; 3];
        for axis in 0..3 {
            let (low, high, n) = (
                self.bounds_low[axis],
                self.bounds_high[axis],
                self.decomposition[axis],
            );
            let x = point[axis];
            if !in_borders([low, high], x) {
                return None;
            }
            // Rounding can put the estimate next to the owner.
            let near = ((x - low) / (high - low) * n as f64) as i32;
            cell[axis] = (near - 1..=near + 1)
                .filter(|p| (0..n).contains(p))
                .find(|&p| in_borders(even_borders(low, high, n, p), x))?;
        }
        Some((cell[0] * self.decomposition[1] + cell[1]) * self.decomposition[2] + cell[2])
    }

    /// Processor-grid shape represented by this directory.
    pub fn decomposition(&self) -> [i32; 3] {
        self.decomposition
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_full_three_dimensional_decomposition() {
        let directory = ParticlePartitionDirectory::new([0.0; 3], [1.0; 3], [2, 2, 2]).unwrap();
        assert_eq!(directory.owner_rank([0.1, 0.1, 0.1]), Some(0));
        assert_eq!(directory.owner_rank([0.1, 0.6, 0.6]), Some(3));
        assert_eq!(directory.owner_rank([0.6, 0.1, 0.6]), Some(5));
        assert_eq!(directory.owner_rank([0.9, 0.9, 0.9]), Some(7));
        assert_eq!(directory.owner_rank([1.0, 0.5, 0.5]), None);
        assert_eq!(directory.owner_rank([1.01, 0.5, 0.5]), None);
    }

    #[test]
    fn rejects_nan_and_non_finite_bounds() {
        assert!(
            ParticlePartitionDirectory::new([f64::NAN, 0.0, 0.0], [1.0; 3], [2, 2, 2]).is_err()
        );
        assert!(
            ParticlePartitionDirectory::new([0.0, f64::NAN, 0.0], [1.0; 3], [2, 2, 2]).is_err()
        );
        assert!(
            ParticlePartitionDirectory::new([0.0; 3], [1.0, 1.0, f64::NAN], [2, 2, 2]).is_err()
        );
        assert!(ParticlePartitionDirectory::new(
            [f64::NEG_INFINITY, 0.0, 0.0],
            [1.0; 3],
            [2, 2, 2]
        )
        .is_err());
        assert!(
            ParticlePartitionDirectory::new([0.0; 3], [1.0, f64::INFINITY, 1.0], [2, 2, 2])
                .is_err()
        );
    }

    #[test]
    fn owner_rank_rejects_nan_and_non_finite_coordinates() {
        let directory = ParticlePartitionDirectory::new([0.0; 3], [1.0; 3], [2, 2, 2]).unwrap();
        assert_eq!(directory.owner_rank([f64::NAN, 0.5, 0.5]), None);
        assert_eq!(directory.owner_rank([0.5, f64::NAN, 0.5]), None);
        assert_eq!(directory.owner_rank([0.5, 0.5, f64::NAN]), None);
        assert_eq!(directory.owner_rank([f64::INFINITY, 0.5, 0.5]), None);
        assert_eq!(directory.owner_rank([0.5, f64::NEG_INFINITY, 0.5]), None);
    }

    /// The owner is the rank that [`Domain::owns`] the point, at every border and close to it.
    #[test]
    #[cfg_attr(miri, ignore = "many cases; too slow under Miri")]
    fn owner_rank_agrees_with_the_domain_at_exact_borders() {
        for (low, high) in [
            ([0.0; 3], [1.0; 3]),
            ([-0.3, 0.7, 0.1], [0.6, 1.9, 0.41]),
            ([0.3, -1e3, 1e5], [0.82, -999.0, 1e5 + 0.7]),
        ] {
            for grid in [[1, 1, 1], [3, 1, 1], [2, 3, 1], [7, 2, 4], [49, 1, 3]] {
                let directory = ParticlePartitionDirectory::new(low, high, grid).unwrap();
                let domains = crate::domain::tests::grid_domains(grid, low, high, [0.0; 3]);
                let middle = [0, 1, 2].map(|d| 0.5 * (low[d] + high[d]));
                for axis in 0..3 {
                    for domain in &domains {
                        for border in [domain.sub_domain_low[axis], domain.sub_domain_high[axis]] {
                            let (below, above) = (border.next_down(), border.next_up());
                            for x in [below.next_down(), below, border, above, above.next_up()] {
                                let mut point = middle;
                                point[axis] = x;
                                let owner = domains.iter().position(|domain| domain.owns(point));
                                let found = directory.owner_rank(point).map(|rank| rank as usize);
                                assert_eq!(found, owner, "{grid:?} {point:?}");
                            }
                        }
                    }
                }
            }
        }
    }
}
