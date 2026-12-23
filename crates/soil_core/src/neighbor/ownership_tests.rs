//! Half lists on several ranks must match brute force even when local atoms lie outside their sub-domain.

use std::sync::Mutex;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;

use super::*;
use crate::comm::tests::ThreadComm;
use crate::{
    borders, comm_setup, Atom, AtomDataRegistry, CommBackend, CommBuffers, CommResource, CommState,
    CommTopology, Domain, ParticleSimScheduleSet,
};

/// An atom owned by the rank holding `home` (fractional) but placed `offset` away from it.
#[derive(Clone, Copy, Debug)]
struct Displaced {
    home: [f64; 3],
    offset: [f64; 3],
    radius: f64,
}

#[derive(Clone, Copy, Debug)]
struct Case {
    decomp: [i32; 3],
    periodic: bool,
    size: [f64; 3],
    tilt_xy: f64,
    newton: bool,
    kernel: NeighborDistanceKernel,
    /// Whether local atoms are sorted by bin first, as in a full rebuild.
    sorted: bool,
}

const CASE: Case = Case {
    decomp: [1; 3],
    periodic: true,
    size: [8.0; 3],
    tilt_xy: 0.0,
    newton: true,
    kernel: NeighborDistanceKernel::Scalar,
    sorted: true,
};

/// Tags in ascending order and the periodic image of the second atom relative to the first.
type PairKey = (u32, u32, [i32; 3]);

fn pair_key(a: u32, b: u32, shift: [i32; 3]) -> PairKey {
    if a > b || (a == b && shift < [0; 3]) {
        (b, a, shift.map(|s| -s))
    } else {
        (a, b, shift)
    }
}

impl Case {
    fn domain(&self, comm: &dyn CommBackend) -> Domain {
        let boundary = if self.periodic { "periodic" } else { "fixed" };
        let config: crate::DomainConfig = toml::from_str(&format!(
            "x_high = {:?}\ny_high = {:?}\nz_high = {:?}\n\
             boundary_x = '{boundary}'\nboundary_y = '{boundary}'\nboundary_z = '{boundary}'",
            self.size[0], self.size[1], self.size[2],
        ))
        .unwrap();
        let mut domain = crate::decompose_domain(&config, comm);
        domain.triclinic = self.tilt_xy != 0.0;
        domain.tilt[0] = self.tilt_xy;
        domain
    }

    fn brute_force(&self, atoms: &[Displaced]) -> Vec<PairKey> {
        let domain = self.domain(&crate::SingleProcessComm::new());
        let images = match (self.periodic, self.size[0] < 4.0) {
            (false, _) => 0,
            (true, false) => 1,
            (true, true) => 2,
        };
        let range = -images..=images;
        let mut pairs = Vec::new();
        for (a, p) in atoms.iter().enumerate() {
            let p_pos = domain.lamda2x(p.home);
            for (b, q) in atoms.iter().enumerate().skip(a) {
                for x in range.clone() {
                    for y in range.clone() {
                        for z in range.clone() {
                            let shift = [x, y, z];
                            if a == b && shift <= [0; 3] {
                                continue;
                            }
                            let image = std::array::from_fn(|d| q.home[d] + f64::from(shift[d]));
                            let q_pos = domain.lamda2x(image);
                            let r2: f64 = (0..3)
                                .map(|d| (q_pos[d] + q.offset[d] - p_pos[d] - p.offset[d]).powi(2))
                                .sum();
                            if r2 < (p.radius + q.radius).powi(2) {
                                pairs.push((a as u32, b as u32, shift));
                            }
                        }
                    }
                }
            }
        }
        pairs
    }

    fn pairs_on_rank(&self, atoms: &[Displaced], comm: ThreadComm) -> Vec<PairKey> {
        let domain = self.domain(&comm);
        let mut local = Atom::new();
        for (tag, atom) in atoms.iter().enumerate() {
            let owned = (0..3).all(|d| {
                atom.home[d] >= domain.sub_lamda_low[d] && atom.home[d] < domain.sub_lamda_high[d]
            });
            if owned {
                let home = domain.lamda2x(atom.home);
                let pos = std::array::from_fn(|d| home[d] + atom.offset[d]);
                local.push_test_atom(tag as u32, pos, atom.radius, 1.0);
            }
        }
        local.nlocal = local.len() as u32;
        local.natoms = atoms.len() as u64;

        let mut neighbor = Neighbor::new();
        neighbor.bin_min_size = 0.1;
        neighbor.newton = self.newton;
        neighbor.distance_kernel = self.kernel;

        let mut app = App::new();
        app.add_resource(local)
            .add_resource(domain)
            .add_resource(neighbor)
            .add_resource(NeighborConfig::default())
            .add_resource(AtomDataRegistry::new())
            .add_resource(CommResource(Box::new(comm)))
            .add_resource(CommBuffers::default())
            .add_resource(CurrentState(CommState::FullRebuild))
            .add_resource(CommTopology {
                swap_directions: [[-1; 3]; 2],
                periodic_swap: [[0.0; 3]; 2],
                swap_data: Vec::new(),
                maxneed: [0; 3],
            });
        app.add_update_system(comm_setup, ParticleSimScheduleSet::Setup)
            .add_update_system(neighbor_setup, ParticleSimScheduleSet::Setup)
            .add_update_system(bin_neighbor_list, ParticleSimScheduleSet::Neighbor)
            .add_update_system(
                borders.label(crate::BORDERS),
                ParticleSimScheduleSet::PreNeighbor,
            );
        if self.sorted {
            app.add_update_system(
                sort_atoms_by_bin.before(crate::BORDERS),
                ParticleSimScheduleSet::PreNeighbor,
            );
        }
        app.prepare();
        app.run();

        let atom = app.get_resource_ref::<Atom>().unwrap();
        let domain = app.get_resource_ref::<Domain>().unwrap();
        let neighbor = app.get_resource_ref::<Neighbor>().unwrap();
        let image = |i: usize| -> [i32; 3] {
            let source = atoms[atom.tag[i] as usize];
            let pos = real_vec3(atom.pos[i]);
            let lam = domain.x2lamda(std::array::from_fn(|d| pos[d] - source.offset[d]));
            std::array::from_fn(|d| (lam[d] - source.home[d]).round() as i32)
        };
        neighbor
            .pairs(atom.nlocal as usize)
            .map(|(i, j)| {
                let (from, to) = (image(i), image(j));
                pair_key(
                    atom.tag[i],
                    atom.tag[j],
                    std::array::from_fn(|d| to[d] - from[d]),
                )
            })
            .collect()
    }

    /// Checks that all ranks together list every pair exactly once (twice in full lists).
    fn check(&self, atoms: &[Displaced]) -> Result<usize, String> {
        let listed = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for comm in ThreadComm::grid(self.decomp) {
                let listed = &listed;
                scope.spawn(move || {
                    let pairs = self.pairs_on_rank(atoms, comm);
                    listed.lock().unwrap().extend(pairs);
                });
            }
        });
        let mut count = std::collections::HashMap::new();
        for key in listed.into_inner().unwrap() {
            *count.entry(key).or_insert(0) += 1;
        }
        let expected = self.brute_force(atoms);
        let copies = if self.newton { 1 } else { 2 };
        let found: Vec<i32> = expected
            .iter()
            .map(|key| count.remove(key).unwrap_or(0))
            .collect();
        let missing = found.iter().filter(|&&n| n < copies).count();
        let extra = found.iter().filter(|&&n| n > copies).count();
        let unknown = count.len();
        if missing + extra + unknown == 0 {
            return Ok(expected.len());
        }
        Err(format!(
            "{} pairs: {missing} missing, {extra} doubled, {unknown} unknown in {self:?}",
            expected.len()
        ))
    }
}

/// Panics with every failing case, or returns the number of pairs checked.
fn check_all(cases: impl IntoIterator<Item = (Case, Vec<Displaced>)>) -> usize {
    let results: Vec<_> = cases
        .into_iter()
        .map(|(c, atoms)| c.check(&atoms))
        .collect();
    let failures: Vec<_> = results.iter().filter_map(|r| r.as_ref().err()).collect();
    assert!(
        failures.is_empty(),
        "{} of {} cases fail:\n{}",
        failures.len(),
        results.len(),
        failures
            .iter()
            .map(|f| f.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
    results.into_iter().flatten().sum()
}

fn directions() -> impl Iterator<Item = [f64; 3]> {
    (0..27)
        .filter(|&code| code != 13)
        .map(|code| [code % 3, code / 3 % 3, code / 9].map(|c| f64::from(c - 1)))
}

/// Quasi-random homes, with offsets of length up to `reach` in every direction.
fn scattered(count: usize, reach: f64, radius: impl Fn(usize) -> f64) -> Vec<Displaced> {
    let unit = |i: usize, g: f64| (g * (i + 1) as f64) % 1.0;
    (0..count)
        .map(|i| Displaced {
            home: [0.754877666, 0.569840291, 0.362437105].map(|g| unit(i, g)),
            offset: [0.819172513, 0.671043607, 0.549700478]
                .map(|g| (2.0 * unit(i, g) - 1.0) * reach / 3f64.sqrt()),
            radius: radius(i),
        })
        .collect()
}

#[test]
#[cfg_attr(miri, ignore = "many threaded cases; too slow under Miri")]
fn a_displaced_atom_is_paired_once_across_every_face_edge_and_corner() {
    let cases = directions().flat_map(|dir| {
        [[1, 1, 1], [2, 1, 1], [1, 2, 2], [2, 2, 2]].map(|decomp| {
            // Ownership changes hands at 0 and 1/2, or at 0 alone on a one-rank axis.
            let atoms = [(1.0, 0.05), (-1.0, 0.3)].map(|(side, depth): (f64, f64)| Displaced {
                home: dir.map(|d| {
                    if d == 0.0 {
                        0.3
                    } else {
                        (-side * d * 0.01f64).rem_euclid(1.0)
                    }
                }),
                offset: dir.map(|d| {
                    if side > 0.0 {
                        d * (0.08 + depth)
                    } else {
                        d * depth
                    }
                }),
                radius: 0.5,
            });
            (Case { decomp, ..CASE }, atoms.to_vec())
        })
    });
    assert_eq!(check_all(cases), 26 * 4);
}

#[test]
#[cfg_attr(miri, ignore = "many threaded cases; too slow under Miri")]
fn displaced_atoms_match_brute_force_on_any_grid() {
    let mut cases = Vec::new();
    for decomp in [[1, 1, 1], [2, 1, 1], [4, 1, 1], [1, 2, 2], [2, 2, 2]] {
        for reach in [0.0, 0.3, 1.5] {
            for (periodic, tilt_xy) in [(true, 0.0), (false, 0.0), (true, 2.5)] {
                for newton in [true, false] {
                    let case = Case {
                        decomp,
                        periodic,
                        tilt_xy,
                        newton,
                        ..CASE
                    };
                    let mixed = |i: usize| 0.3 + 0.4 * ((i * 7) % 10) as f64 / 10.0;
                    cases.push((case, scattered(150, reach, |_| 0.6)));
                    cases.push((
                        Case {
                            sorted: false,
                            ..case
                        },
                        scattered(150, reach, mixed),
                    ));
                    cases.push((
                        Case {
                            kernel: NeighborDistanceKernel::Simd,
                            ..case
                        },
                        scattered(150, reach, mixed),
                    ));
                }
            }
        }
    }
    assert!(check_all(cases) > 10_000);
}

#[test]
#[cfg_attr(miri, ignore = "many threaded cases; too slow under Miri")]
fn cutoffs_wider_than_a_sub_domain_reach_displaced_atoms() {
    let cases = [[4, 1, 1], [1, 4, 1], [1, 1, 4]].map(|decomp| {
        let case = Case { decomp, ..CASE };
        (case, scattered(80, 0.9, |_| 1.2))
    });
    assert!(check_all(cases) > 900);
}

#[test]
#[cfg_attr(miri, ignore = "threads; too slow under Miri")]
fn self_images_and_repeated_images_are_paired_once() {
    let mut cases = Vec::new();
    for tilt_xy in [0.0, 0.31] {
        for count in [1, 2, 5] {
            for reach in [0.0, 0.1] {
                let case = Case {
                    size: [1.1, 1.3, 1.7],
                    tilt_xy,
                    ..CASE
                };
                // The cutoff passes the box length, so each pair is seen through several images.
                cases.push((case, scattered(count, reach, |_| 0.7)));
            }
        }
    }
    assert!(check_all(cases) > 100);
}

#[test]
#[cfg_attr(miri, ignore = "threads; too slow under Miri")]
fn aligned_atoms_with_rounded_images_are_paired_once() {
    // Lattice planes coincide with each other and with the faces; 0.1-type lengths make images round.
    let lattice: Vec<_> = (0..216)
        .map(|i| Displaced {
            home: [i % 6, i / 6 % 6, i / 36].map(|c| c as f64 / 6.0),
            offset: [0.0; 3],
            radius: 0.06,
        })
        .collect();
    let cases = [[1, 1, 1], [2, 1, 1], [3, 1, 1], [2, 2, 1]].map(|decomp| {
        let case = Case {
            decomp,
            size: [0.6, 0.6, 0.6],
            ..CASE
        };
        (case, lattice.clone())
    });
    assert_eq!(check_all(cases), 4 * 216 * 3);
}
