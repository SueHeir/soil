//! Simulation box geometry, domain decomposition, and periodic boundary conditions.

use std::fmt;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    Atom, AtomDataRegistry, CommBackend, CommResource, CommState, Config, Neighbor,
    ParticleSimScheduleSet, Real, ScheduleSetupSet,
};
use grass_scheduler::prelude::CurrentState;

/// Type-level label for [`domain_read_input`].
pub struct DomainReadInputSystem;
impl SystemLabel for DomainReadInputSystem {
    const NAME: &'static str = "domain_read_input";
}
/// Stable scheduler key for [`domain_read_input`].
pub const DOMAIN_READ_INPUT: SystemKey<DomainReadInputSystem> = SystemKey::new();

/// Type-level label for [`shrink_wrap`].
pub struct ShrinkWrapSystem;
impl SystemLabel for ShrinkWrapSystem {
    const NAME: &'static str = "shrink_wrap";
}
/// Stable scheduler key for [`shrink_wrap`].
pub const SHRINK_WRAP: SystemKey<ShrinkWrapSystem> = SystemKey::new();

/// Type-level label for [`pbc`].
pub struct PbcSystem;
impl SystemLabel for PbcSystem {
    const NAME: &'static str = "pbc";
}
/// Stable scheduler key for [`pbc`].
pub const PBC: SystemKey<PbcSystem> = SystemKey::new();

#[inline]
fn to_f64(x: impl Into<f64>) -> f64 {
    x.into()
}

fn default_one_f64() -> f64 {
    1.0
}
fn default_periodic() -> BoundaryType {
    BoundaryType::Periodic
}

/// Boundary condition type for a single axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BoundaryType {
    /// Atoms exiting one face re-enter from the opposite face.
    #[default]
    Periodic,
    /// Static box face; atoms that leave the box are removed.
    Fixed,
    /// Box face auto-adjusts each step to encompass all atoms plus padding.
    ShrinkWrap,
}

/// TOML `[domain]` simulation box boundaries and boundary types.
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct DomainConfig {
    /// Lower x boundary of the simulation box.
    #[serde(default, alias = "x_lo")]
    pub x_low: f64,
    /// Upper x boundary of the simulation box.
    #[serde(default = "default_one_f64", alias = "x_hi")]
    pub x_high: f64,
    /// Lower y boundary of the simulation box.
    #[serde(default, alias = "y_lo")]
    pub y_low: f64,
    /// Upper y boundary of the simulation box.
    #[serde(default = "default_one_f64", alias = "y_hi")]
    pub y_high: f64,
    /// Lower z boundary of the simulation box.
    #[serde(default, alias = "z_lo")]
    pub z_low: f64,
    /// Upper z boundary of the simulation box.
    #[serde(default = "default_one_f64", alias = "z_hi")]
    pub z_high: f64,
    /// Boundary type for the x axis.
    #[serde(default = "default_periodic")]
    pub boundary_x: BoundaryType,
    /// Boundary type for the y axis.
    #[serde(default = "default_periodic")]
    pub boundary_y: BoundaryType,
    /// Boundary type for the z axis.
    #[serde(default = "default_periodic")]
    pub boundary_z: BoundaryType,
    /// Padding added on each side of shrink-wrap boundaries (`0.0` = auto).
    #[serde(default)]
    pub shrink_wrap_padding: f64,
}

impl DomainConfig {
    /// Return the boundary types as a 3-element array `[x, y, z]`.
    pub fn boundary_types(&self) -> [BoundaryType; 3] {
        [self.boundary_x, self.boundary_y, self.boundary_z]
    }
}

impl Default for DomainConfig {
    fn default() -> Self {
        DomainConfig {
            x_low: 0.0,
            x_high: 1.0,
            y_low: 0.0,
            y_high: 1.0,
            z_low: 0.0,
            z_high: 1.0,
            boundary_x: BoundaryType::Periodic,
            boundary_y: BoundaryType::Periodic,
            boundary_z: BoundaryType::Periodic,
            shrink_wrap_padding: 0.0,
        }
    }
}

/// Validation failures for [`DomainConfig`] that depend on the active runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DomainValidationError {
    /// Shrink-wrap changes global box bounds dynamically; SOIL does not yet
    /// support recomputing MPI sub-domain bounds from those changes.
    ShrinkWrapWithMpi {
        /// Number of MPI ranks in the active communicator.
        ranks: i32,
    },
}

impl fmt::Display for DomainValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DomainValidationError::ShrinkWrapWithMpi { ranks } => write!(
                f,
                "[domain] shrink-wrap boundaries are not supported with MPI rank count {ranks}; \
                 use fixed or periodic boundaries, or run with one MPI rank"
            ),
        }
    }
}

impl std::error::Error for DomainValidationError {}

/// Whether a rank with the borders `[low, high)` along an axis owns the coordinate `x`: the one rule
/// for ownership, so that every coordinate in the box has exactly one owner.
#[inline]
pub(crate) fn in_borders([low, high]: [f64; 2], x: f64) -> bool {
    low <= x && x < high
}

/// Borders along an axis of the rank at place `p`, of `n` ranks that share `[low, high)` evenly.
pub(crate) fn even_borders(low: f64, high: f64, n: i32, p: i32) -> [f64; 2] {
    let delta = (high - low) / n as f64;
    let end = if p + 1 == n {
        high
    } else {
        low + delta * (p + 1) as f64
    };
    [low + delta * p as f64, end]
}

/// Simulation box geometry, sub-domain bounds, tilt factors, and boundary types.
pub struct Domain {
    /// Global lower box corner `[x, y, z]`.
    pub boundaries_low: [f64; 3],
    /// Global upper box corner `[x, y, z]`.
    pub boundaries_high: [f64; 3],
    /// Lower corner of this rank's sub-domain `[x, y, z]`.
    pub sub_domain_low: [f64; 3],
    /// Upper corner of this rank's sub-domain `[x, y, z]`.
    pub sub_domain_high: [f64; 3],
    /// Per-axis extent of this rank's sub-domain.
    pub sub_length: [f64; 3],
    /// Global box volume.
    pub volume: f64,
    /// Per-axis extent of the global box.
    pub size: [f64; 3],
    /// Per-axis boundary condition type.
    pub boundary_type: [BoundaryType; 3],
    /// Shrink-wrap padding (`0.0` falls back to `ghost_cutoff`).
    pub shrink_wrap_padding: f64,
    /// Set when domain or sub-domain bounds change to request a full rebuild; cleared by neighbor rebinning.
    pub bounds_changed: bool,
    /// Ghost atom communication cutoff (`0.0` uses per-atom `cutoff_radius * 4.0`).
    pub ghost_cutoff: f64,
    /// Upper-triangular triclinic tilt factors `[xy, xz, yz]`.
    pub tilt: [f64; 3],
    /// Whether the box is non-orthogonal.
    pub triclinic: bool,
    /// Relative velocity of upper box edges for Lees–Edwards velocity remap.
    pub boundary_vel: [f64; 3],
    /// Lower sub-domain bound in fractional (lamda) coordinates.
    pub sub_lamda_low: [f64; 3],
    /// Upper sub-domain bound in fractional (lamda) coordinates.
    pub sub_lamda_high: [f64; 3],
}

impl Default for Domain {
    fn default() -> Self {
        Self::new()
    }
}

impl Domain {
    /// Create a unit-cube `[0, 1]^3` periodic [`Domain`].
    pub fn new() -> Self {
        Domain {
            boundaries_high: [1.0; 3],
            boundaries_low: [0.0; 3],
            sub_domain_low: [0.0; 3],
            sub_domain_high: [1.0; 3],
            sub_length: [1.0; 3],
            size: [1.0; 3],
            boundary_type: [BoundaryType::Periodic; 3],
            shrink_wrap_padding: 0.0,
            bounds_changed: false,
            volume: 1.0,
            ghost_cutoff: 0.0,
            tilt: [0.0; 3],
            triclinic: false,
            boundary_vel: [0.0; 3],
            sub_lamda_low: [0.0; 3],
            sub_lamda_high: [1.0; 3],
        }
    }

    /// Recompute `size`, `sub_length`, and `volume` from current bounds.
    pub fn update_derived(&mut self) {
        for d in 0..3 {
            self.size[d] = self.boundaries_high[d] - self.boundaries_low[d];
            self.sub_length[d] = self.sub_domain_high[d] - self.sub_domain_low[d];
        }
        self.volume = self.size[0] * self.size[1] * self.size[2];
    }

    /// Whether axis `d` is periodic.
    #[inline]
    pub fn is_periodic(&self, d: usize) -> bool {
        self.boundary_type[d] == BoundaryType::Periodic
    }

    /// Whether axis `d` is shrink-wrap.
    #[inline]
    pub fn is_shrink_wrap(&self, d: usize) -> bool {
        self.boundary_type[d] == BoundaryType::ShrinkWrap
    }

    /// Return periodic flags as `[x, y, z]`.
    pub fn periodic_flags(&self) -> [bool; 3] {
        [
            self.is_periodic(0),
            self.is_periodic(1),
            self.is_periodic(2),
        ]
    }

    /// Whether this rank owns the position `pos`.
    ///
    /// A rank owns a position if it lies in its half-open subdomain, `low <= x < high` on every
    /// axis, in fractional coordinates for a tilted box. Every position in the box has exactly one
    /// owner. After an [`exchange`](crate::exchange), every particle is on the rank that owns its
    /// stored position. Positions outside the box, also those at its upper faces, have no owner
    /// until they are wrapped.
    ///
    /// In single and mixed precision, rounding can move a position across a border when it is
    /// stored, so pass the stored value to find the owner of a stored particle.
    #[inline]
    pub fn owns(&self, pos: [f64; 3]) -> bool {
        self.owns_along(pos) == [true; 3]
    }

    /// The same as [`owns`](Self::owns), separately for each axis.
    #[inline]
    pub fn owns_along(&self, pos: [f64; 3]) -> [bool; 3] {
        let (x, low, high) = if self.triclinic {
            (self.x2lamda(pos), self.sub_lamda_low, self.sub_lamda_high)
        } else {
            (pos, self.sub_domain_low, self.sub_domain_high)
        };
        std::array::from_fn(|d| in_borders([low[d], high[d]], x[d]))
    }

    /// Convert a real-space point to fractional (lamda) coordinates in `[0, 1)^3`.
    #[inline]
    pub fn x2lamda(&self, r: [f64; 3]) -> [f64; 3] {
        let [xy, xz, yz] = self.tilt;
        let lz = (r[2] - self.boundaries_low[2]) / self.size[2];
        let ly = (r[1] - self.boundaries_low[1] - yz * lz) / self.size[1];
        let lx = (r[0] - self.boundaries_low[0] - xy * ly - xz * lz) / self.size[0];
        [lx, ly, lz]
    }

    /// Convert fractional (lamda) box coordinates back to real space (`r = origin + H * lam`).
    #[inline]
    pub fn lamda2x(&self, lam: [f64; 3]) -> [f64; 3] {
        let [xy, xz, yz] = self.tilt;
        [
            self.boundaries_low[0] + self.size[0] * lam[0] + xy * lam[1] + xz * lam[2],
            self.boundaries_low[1] + self.size[1] * lam[1] + yz * lam[2],
            self.boundaries_low[2] + self.size[2] * lam[2],
        ]
    }
}

/// Compute [`Domain`] from config using uniform Cartesian grid decomposition.
pub fn decompose_domain(config: &DomainConfig, comm: &dyn CommBackend) -> Domain {
    let boundaries_low = [config.x_low, config.y_low, config.z_low];
    let boundaries_high = [config.x_high, config.y_high, config.z_high];
    let size = [
        boundaries_high[0] - boundaries_low[0],
        boundaries_high[1] - boundaries_low[1],
        boundaries_high[2] - boundaries_low[2],
    ];
    let boundary_types = config.boundary_types();

    let proc_decomp = comm.processor_decomposition();
    let proc_pos = comm.processor_position();

    let mut sub_domain_low = [0.0; 3];
    let mut sub_domain_high = [0.0; 3];
    let mut sub_length = [0.0; 3];
    let mut sub_lamda_low = [0.0; 3];
    let mut sub_lamda_high = [0.0; 3];

    for d in 0..3 {
        let n = proc_decomp[d];
        let p = proc_pos[d];
        [sub_domain_low[d], sub_domain_high[d]] =
            even_borders(boundaries_low[d], boundaries_high[d], n, p);
        sub_length[d] = sub_domain_high[d] - sub_domain_low[d];
        sub_lamda_low[d] = p as f64 / n as f64;
        sub_lamda_high[d] = if p + 1 == n {
            1.0
        } else {
            (p + 1) as f64 / n as f64
        };
    }

    Domain {
        boundaries_low,
        boundaries_high,
        sub_domain_low,
        sub_domain_high,
        sub_length,
        size,
        boundary_type: boundary_types,
        shrink_wrap_padding: config.shrink_wrap_padding,
        bounds_changed: false,
        volume: size[0] * size[1] * size[2],
        ghost_cutoff: 0.0,
        tilt: [0.0; 3],
        triclinic: false,
        boundary_vel: [0.0; 3],
        sub_lamda_low,
        sub_lamda_high,
    }
}

/// Validate a [`DomainConfig`] against the active communicator.
pub fn validate_domain_config(
    config: &DomainConfig,
    comm: &dyn CommBackend,
) -> Result<(), DomainValidationError> {
    let has_shrink_wrap = config.boundary_types().contains(&BoundaryType::ShrinkWrap);
    if comm.size() > 1 && has_shrink_wrap {
        return Err(DomainValidationError::ShrinkWrapWithMpi { ranks: comm.size() });
    }
    Ok(())
}

/// Validate and compute [`Domain`] from config using uniform Cartesian grid decomposition.
pub fn try_decompose_domain(
    config: &DomainConfig,
    comm: &dyn CommBackend,
) -> Result<Domain, DomainValidationError> {
    validate_domain_config(config, comm)?;
    Ok(decompose_domain(config, comm))
}

/// Compute `px + 1` equal-count split planes spanning `[lo, hi]` from a particle histogram.
pub fn balanced_planes(hist: &[f64], lo: f64, hi: f64, px: usize) -> Vec<f64> {
    let nbins = hist.len();
    let w = (hi - lo) / nbins.max(1) as f64;
    let total: f64 = hist.iter().sum();
    let mut planes = vec![lo; px + 1];
    planes[px] = hi;
    if total <= 0.0 || px < 2 || nbins == 0 {
        for (r, p) in planes.iter_mut().enumerate() {
            *p = lo + (hi - lo) * r as f64 / px as f64;
        }
        return planes;
    }
    let mut cum = 0.0;
    let mut b = 0usize;
    for (i, plane) in planes[1..px].iter_mut().enumerate() {
        let r = i + 1;
        let target = total * r as f64 / px as f64;
        while b < nbins && cum + hist[b] < target {
            cum += hist[b];
            b += 1;
        }
        let frac = if b < nbins && hist[b] > 0.0 {
            (target - cum) / hist[b]
        } else {
            0.0
        };
        *plane = (lo + (b as f64 + frac) * w).clamp(lo, hi);
    }
    planes
}

/// Moves the borders `old` towards `target`, but only so far that one [`exchange`](crate::exchange)
/// brings every particle to its new rank; the rest of the way is left to the next calls.
///
/// A particle can only go to the next rank. `extents` are the lowest and highest particle of each
/// rank, which may already be beyond its borders and, on a periodic axis, beyond the box. No rank
/// gets narrower than `width`, and no border comes closer than `margin` to a particle that must stay
/// on one side of it.
fn limited_planes(
    old: &[f64],
    target: &[f64],
    extents: &[Option<[f64; 2]>],
    width: f64,
    margin: f64,
    periodic: bool,
) -> Vec<f64> {
    let px = extents.len();
    let (lo, hi) = (old[0], old[px]);
    let size = hi - lo;
    // Every rank must stay within its old neighbors: border `k` above all of rank `k - 2` and not
    // above any of rank `k + 1`. Beyond the ends of the box lie the images of the ranks there.
    // Two ranks are neighbors on both sides.
    let extent = |rank: usize, image: f64| {
        let counts = px > 2 && (image == 0.0 || periodic);
        extents[rank]
            .filter(|_| counts)
            .map(|ends| ends.map(|x| x + image))
    };
    let mut low = vec![lo; px + 1];
    let mut high = vec![hi; px + 1];
    for k in 1..px {
        let below = if k > 1 {
            extent(k - 2, 0.0)
        } else {
            extent(px - 1, -size)
        };
        low[k] = (low[k - 1] + width).max(below.map_or(lo, |[_, x]| x + margin));
    }
    for k in (1..px).rev() {
        let above = if k + 1 < px {
            extent(k + 1, 0.0)
        } else {
            extent(0, size)
        };
        high[k] = (high[k + 1] - width).min(above.map_or(hi, |[x, _]| x - margin));
    }
    if (1..px).any(|k| low[k] > high[k]) {
        return old.to_vec();
    }
    let mut best = old.to_vec();
    for k in 1..px {
        best[k] = target[k].clamp(low[k], high[k]).max(best[k - 1] + width);
    }
    for k in (1..px).rev() {
        best[k] = best[k].min(best[k + 1] - width);
    }
    if px == 2 {
        return best;
    }

    // On a periodic axis, a particle that has to go far can also be sent the other way round.
    let arrives = |new: &[f64]| {
        extents.iter().enumerate().all(|(rank, ends)| {
            let ends = ends.iter().flatten();
            ends.flat_map(|x| [x - margin, x + margin]).all(|x| {
                let x = if periodic {
                    lo + (x - lo).rem_euclid(size)
                } else {
                    x
                };
                let x = x.clamp(lo, hi.next_down());
                let here = [new[rank], new[rank + 1]];
                let way = crate::comm::direction(x, here, size, periodic, px);
                let to = (rank as i32 + way).rem_euclid(px as i32) as usize;
                in_borders([new[to], new[to + 1]], x)
            })
        })
    };
    let mut part = 1.0;
    for _ in 0..16 {
        let between = |(old, best): (&f64, &f64)| old + part * (best - old);
        let new: Vec<f64> = old.iter().zip(&best).map(between).collect();
        if arrives(&new) {
            return new;
        }
        part *= 0.5;
    }
    old.to_vec()
}

/// Borders of this rank along x; in a tilted box those at the height of its origin.
fn x_borders(domain: &Domain) -> [f64; 2] {
    if domain.triclinic {
        [domain.sub_lamda_low[0], domain.sub_lamda_high[0]]
            .map(|lamda| domain.boundaries_low[0] + domain.size[0] * lamda)
    } else {
        [domain.sub_domain_low[0], domain.sub_domain_high[0]]
    }
}

/// Coordinate along x that decides which rank owns `pos`, in the units of [`x_borders`].
fn along_x(domain: &Domain, pos: [Real; 3]) -> f64 {
    if domain.triclinic {
        domain.boundaries_low[0] + domain.size[0] * domain.x2lamda(pos.map(to_f64))[0]
    } else {
        to_f64(pos[0])
    }
}

/// Bound on the change of [`along_x`] by rounding, until the exchange computes it again.
///
/// Wrapping a particle stores every coordinate again, rounded in proportion to its size, which can
/// be far more than that of the box. In a tilted box, the errors of y and z also move the coordinate
/// along x, by the tilt. That and the computation take fewer than 16 rounding steps.
fn rounding_margin(domain: &Domain) -> f64 {
    let [xy, xz, yz] = domain
        .tilt
        .map(|tilt| if domain.triclinic { tilt.abs() } else { 0.0 });
    let largest = |d: usize| {
        domain.boundaries_low[d]
            .abs()
            .max(domain.boundaries_high[d].abs())
    };
    let (x, y, z) = (largest(0) + xy + xz, largest(1) + yz, largest(2));
    let [_, along_y, along_z] = x_per_shift(domain);
    let steps = 16.0 * to_f64(Real::EPSILON) * (x + along_y.abs() * y + along_z.abs() * z);
    steps.max(1.0e-9 * domain.size[0])
}

/// How far a particle moves along [`along_x`] per length of its motion in x, y and z.
fn x_per_shift(domain: &Domain) -> [f64; 3] {
    if !domain.triclinic {
        return [1.0, 0.0, 0.0];
    }
    let [xy, xz, yz] = domain.tilt;
    let [_, ly, lz] = domain.size;
    [1.0, -xy / ly, (xy * yz / ly - xz) / lz]
}

/// Least width of a rank for the balancer with `ranks` ranks along x.
///
/// Ghosts need more hops, and the grid more bins, the narrower a rank is.
fn least_width(domain: &Domain, ranks: usize) -> f64 {
    (0.25 * domain.ghost_cutoff).min(0.5 * domain.size[0] / ranks as f64)
}

/// Lowest and highest local particle along x, as the periodic image next to this rank.
fn x_extent(atoms: &Atom, domain: &Domain) -> [f64; 2] {
    let [sub_low, sub_high] = x_borders(domain);
    let (low, high, size) = (
        domain.boundaries_low[0],
        domain.boundaries_high[0],
        domain.size[0],
    );
    let mut extent = [f64::INFINITY, f64::NEG_INFINITY];
    for pos in &atoms.pos[..atoms.nlocal as usize] {
        let mut x = along_x(domain, *pos);
        if domain.is_periodic(0) {
            let middle = 0.5 * (sub_low + sub_high);
            x -= size * ((x - middle) / size).round();
        } else if !(low..high).contains(&x) {
            continue; // It will be removed.
        }
        extent = [extent[0].min(x), extent[1].max(x)];
    }
    extent
}

/// Rebalance x-axis sub-domain bounds by global particle count and set `bounds_changed`.
///
/// With three or more ranks along x, large moves of the borders take several calls.
pub fn rebalance_x(atoms: &Atom, domain: &mut Domain, comm: &dyn CommBackend, nbins: usize) {
    let px = comm.processor_decomposition()[0] as usize;
    let lo = domain.boundaries_low[0];
    let hi = domain.boundaries_high[0];
    if px < 2 || hi <= lo {
        return;
    }
    let nbins = nbins.max(1);
    let w = (hi - lo) / nbins as f64;
    let mut hist = vec![0.0f64; nbins];
    for i in 0..atoms.nlocal as usize {
        let b = ((along_x(domain, atoms.pos[i]) - lo) / w)
            .floor()
            .clamp(0.0, (nbins - 1) as f64) as usize;
        hist[b] += 1.0;
    }
    for h in hist.iter_mut() {
        *h = comm.all_reduce_sum_f64(*h);
    }
    let target = balanced_planes(&hist, lo, hi, px);
    let r = comm.processor_position()[0] as usize;
    let [border, _] = x_borders(domain);
    let [lowest, highest] = x_extent(atoms, domain);
    // The smallest value on the ranks at place `k` along x.
    let least =
        |k: usize, value: f64| comm.all_reduce_min_f64(if k == r { value } else { f64::INFINITY });
    let mut old: Vec<f64> = (0..px).map(|k| least(k, border)).collect();
    old[0] = lo;
    old.push(hi);
    let extents: Vec<_> = (0..px)
        .map(|k| [least(k, lowest), -least(k, -highest)])
        .map(|ends| (ends[0] <= ends[1]).then_some(ends))
        .collect();
    let (width, margin) = (least_width(domain, px), rounding_margin(domain));
    let planes = limited_planes(
        &old,
        &target,
        &extents,
        width,
        margin,
        domain.is_periodic(0),
    );
    set_x_borders(domain, [planes[r], planes[r + 1]]);
}

fn set_x_borders(domain: &mut Domain, [low, high]: [f64; 2]) {
    let start = domain.boundaries_low[0];
    domain.sub_domain_low[0] = low;
    domain.sub_domain_high[0] = high;
    domain.sub_length[0] = high - low;
    domain.sub_lamda_low[0] = (low - start) / domain.size[0];
    domain.sub_lamda_high[0] = (high - start) / domain.size[0];
    domain.bounds_changed = true;
}

/// Stops all ranks if a particle could cross a whole rank between two rebuilds.
///
/// The displacement check lets a particle move by `(skin_fraction - 1)` times its cutoff radius.
fn check_skin(atoms: &Atom, domain: &Domain, neighbor: &Neighbor, comm: &dyn CommBackend) {
    let ranks = comm.processor_decomposition()[0] as usize;
    if ranks < 3 {
        return; // Every other rank is a neighbor.
    }
    let radii = atoms.cutoff_radius[..atoms.nlocal as usize].iter();
    let radius = -comm.all_reduce_min_f64(-radii.map(|&r| to_f64(r)).fold(0.0, f64::max));
    let along: f64 = x_per_shift(domain).iter().map(|x| x * x).sum();
    let moved = (neighbor.skin_fraction - 1.0) * radius * along.sqrt();
    let width = least_width(domain, ranks);
    assert!(
        moved <= width,
        "load balancing may make a rank {width} wide along x, but with [neighbor] skin_fraction = {} \
         a particle may move {moved} before the next rebuild and pass it; use a smaller \
         skin_fraction or fewer ranks along x",
        neighbor.skin_fraction
    );
}

/// Cadence and histogram resolution for periodic dynamic load balancing.
pub struct LoadBalanceConfig {
    /// Rebalance every `every`-th step (`0` disables).
    pub every: usize,
    /// Histogram bins along the balanced axis.
    pub nbins: usize,
}

#[derive(Default)]
struct LoadBalanceCounter(usize);

fn load_balance_system(
    atoms: Res<Atom>,
    mut domain: ResMut<Domain>,
    comm: Res<CommResource>,
    cfg: Res<LoadBalanceConfig>,
    neighbor: Option<Res<Neighbor>>,
    mut counter: ResMut<LoadBalanceCounter>,
) {
    counter.0 += 1;
    let due = cfg.every > 0 && counter.0.is_multiple_of(cfg.every);
    if let Some(neighbor) = neighbor.filter(|_| due || (cfg.every > 0 && counter.0 == 1)) {
        check_skin(&atoms, &domain, &neighbor, &**comm);
    }
    if !due {
        return;
    }
    rebalance_x(&atoms, &mut domain, &**comm, cfg.nbins);
}

/// Registers periodic 1D x-axis dynamic load balancing ahead of the rebuild decision.
///
/// A rank can become as narrow as a quarter of the ghost cutoff, or half an even share of the box if
/// that is less. With three or more ranks along x, no particle may cross such a rank between two
/// rebuilds. The run stops if `skin_fraction` allows that. It is not checked for particles that move
/// more than half their cutoff radius in one step, or if `every` of `[neighbor]` is used without
/// `check`.
pub struct LoadBalancePlugin {
    /// Rebalance every `every` steps (`0` disables).
    pub every: usize,
    /// Number of histogram bins along x.
    pub nbins: usize,
}

impl Plugin for LoadBalancePlugin {
    fn build(&self, app: &mut App) {
        app.add_resource(LoadBalanceConfig {
            every: self.every,
            nbins: self.nbins,
        });
        app.add_resource(LoadBalanceCounter(0));
        app.add_update_system(
            load_balance_system.before(crate::DECIDE_REBUILD),
            ParticleSimScheduleSet::PreExchange,
        );
    }
}

// ── Plugin ───────────────────────────────────────────────────────────────────

/// Registers [`Domain`] resource and periodic boundary condition systems.
pub struct DomainPlugin;

impl Plugin for DomainPlugin {
    fn default_config(&self) -> Option<&str> {
        Some(
            r#"[domain]
# Simulation box boundaries (also accepts x_lo/x_hi, y_lo/y_hi, z_lo/z_hi)
x_low = 0.0
x_high = 1.0
y_low = 0.0
y_high = 1.0
z_low = 0.0
z_high = 1.0
# Boundary type per axis: "periodic", "fixed", or "shrink-wrap"
boundary_x = "periodic"
boundary_y = "periodic"
boundary_z = "periodic"
# Padding for shrink-wrap boundaries [simulation units]. 0 = auto (use ghost cutoff).
# shrink_wrap_padding = 0.0"#,
        )
    }

    fn build(&self, app: &mut App) {
        Config::load::<DomainConfig>(app, "domain");
        install_domain(app);
    }

    fn try_build(&self, app: &mut App) -> Result<(), AppError> {
        let config = Config::try_load::<DomainConfig>(app, "domain")
            .map_err(|error| AppError::message(error.to_string()))?;
        if let Some(comm) = app.get_resource_ref::<CommResource>() {
            validate_domain_config(&config, &**comm)
                .map_err(|error| AppError::message(error.to_string()))?;
        }
        install_domain(app);
        Ok(())
    }
}

fn install_domain(app: &mut App) {
    app.add_resource(Domain::new())
        .add_setup_system(
            domain_read_input
                .label(DOMAIN_READ_INPUT)
                .run_if(first_stage_only()),
            ScheduleSetupSet::Setup,
        )
        .add_update_system(
            shrink_wrap.label(SHRINK_WRAP).before(crate::DECIDE_REBUILD),
            ParticleSimScheduleSet::PreExchange,
        )
        .add_update_system(
            pbc.label(PBC)
                .after(crate::DECIDE_REBUILD)
                .after(crate::remove_ghost_atoms)
                .run_if(in_state(CommState::FullRebuild)),
            ParticleSimScheduleSet::PreExchange,
        );
}

fn boundary_type_char(bt: BoundaryType) -> char {
    match bt {
        BoundaryType::Periodic => 'p',
        BoundaryType::Fixed => 'f',
        BoundaryType::ShrinkWrap => 's',
    }
}

/// Setup system: read `[domain]` config and initialize the [`Domain`] resource.
pub fn domain_read_input(
    config: Res<DomainConfig>,
    comm: Res<CommResource>,
    mut domain: ResMut<Domain>,
) {
    let boundary_types = config.boundary_types();

    let has_shrink_wrap = boundary_types.contains(&BoundaryType::ShrinkWrap);

    validate_domain_config(&config, &**comm)
        .expect("DomainPlugin validates configuration before setup");

    if comm.rank() == 0 {
        println!(
            "Domain: {} {} {} {} {} {}",
            config.x_low, config.x_high, config.y_low, config.y_high, config.z_low, config.z_high
        );
        println!(
            "Domain: boundary {} {} {}",
            boundary_type_char(boundary_types[0]),
            boundary_type_char(boundary_types[1]),
            boundary_type_char(boundary_types[2]),
        );
        if has_shrink_wrap {
            if config.shrink_wrap_padding > 0.0 {
                println!(
                    "Domain: shrink-wrap padding = {}",
                    config.shrink_wrap_padding
                );
            } else {
                println!("Domain: shrink-wrap padding = auto (ghost cutoff)");
            }
        }
    }

    *domain = decompose_domain(&config, &**comm);
}

/// Update shrink-wrap bounds to encompass all local positions plus padding; returns `true` if changed.
pub fn shrink_wrap_update(domain: &mut Domain, positions: &[[f64; 3]], nlocal: usize) -> bool {
    shrink_wrap_update_impl(domain, positions, nlocal)
}

fn shrink_wrap_update_impl<T: Copy + Into<f64>>(
    domain: &mut Domain,
    positions: &[[T; 3]],
    nlocal: usize,
) -> bool {
    let nlocal = nlocal.min(positions.len());
    let any_shrink =
        domain.is_shrink_wrap(0) || domain.is_shrink_wrap(1) || domain.is_shrink_wrap(2);
    if !any_shrink || nlocal == 0 {
        return false;
    }

    let padding = if domain.shrink_wrap_padding > 0.0 {
        domain.shrink_wrap_padding
    } else if domain.ghost_cutoff > 0.0 {
        domain.ghost_cutoff
    } else {
        let max_size = domain.size[0].max(domain.size[1]).max(domain.size[2]);
        if max_size > 0.0 {
            max_size * 0.01
        } else {
            1.0
        }
    };

    let mut changed = false;

    for d in 0..3 {
        if !domain.is_shrink_wrap(d) {
            continue;
        }

        let mut pos_min = f64::INFINITY;
        let mut pos_max = f64::NEG_INFINITY;
        for pos in &positions[..nlocal] {
            let p: f64 = pos[d].into();
            pos_min = pos_min.min(p);
            pos_max = pos_max.max(p);
        }

        let new_low = pos_min - padding;
        let new_high = pos_max + padding;

        let tol = 1e-12;
        if (new_low - domain.boundaries_low[d]).abs() > tol
            || (new_high - domain.boundaries_high[d]).abs() > tol
        {
            domain.boundaries_low[d] = new_low;
            domain.boundaries_high[d] = new_high;
            domain.sub_domain_low[d] = new_low;
            domain.sub_domain_high[d] = new_high;
            changed = true;
        }
    }

    if changed {
        domain.update_derived();
        domain.bounds_changed = true;
    }
    changed
}

/// Update shrink-wrap boundaries each step before [`decide_rebuild`](crate::decide_rebuild).
pub fn shrink_wrap(atoms: Res<Atom>, mut domain: ResMut<Domain>) {
    shrink_wrap_update_impl(&mut domain, &atoms.pos, atoms.nlocal as usize);
}

/// Position inside `[low, high)` and number of boxes crossed, if finite and countable.
#[inline]
fn wrap_periodic(pos: f64, low: f64, high: f64) -> Option<(f64, i32)> {
    // `low + size` can round to another number than `high`, the end of the last subdomain.
    let size = high - low;
    if size <= 0.0 || (pos >= low && pos < high) {
        return Some((pos, 0));
    }
    let boxes = ((pos - low) / size).floor();
    if boxes.is_nan() || boxes.abs() >= f64::from(i32::MAX) {
        return None;
    }
    let mut shift = boxes as i32;
    let mut wrapped = pos - f64::from(shift) * size;
    // Sub-ULP below `low` can round up to `high` after adding `size`.
    if wrapped >= high {
        wrapped = low;
        shift += 1;
    }
    Some((wrapped, shift))
}

/// [`wrap_periodic`] for a stored coordinate, which rounding may not move out of the box.
#[inline]
fn wrap_real(pos: Real, low: f64, high: f64) -> Option<(Real, i32)> {
    let (wrapped, shift) = wrap_periodic(to_f64(pos), low, high)?;
    let rounded = wrapped as Real;
    if high <= low || (to_f64(rounded) >= low && to_f64(rounded) < high) {
        return Some((rounded, shift));
    }
    // The smallest coordinate that is not below `low`.
    let mut face = low as Real;
    if to_f64(face) < low {
        face = face.next_up();
    }
    Some((face, shift + i32::from(to_f64(rounded) >= high)))
}

/// Position of `lamda`, moved by rounding steps until it maps back into every periodic axis.
fn wrapped_position(domain: &Domain, mut lamda: [f64; 3], shift: &mut [i32; 3]) -> [Real; 3] {
    let periodic = domain.periodic_flags();
    let mut step = to_f64(Real::EPSILON);
    loop {
        let pos = domain.lamda2x(lamda).map(|x| x as Real);
        let back = domain.x2lamda(pos.map(to_f64));
        let mut inside = true;
        for d in (0..3).filter(|&d| periodic[d]) {
            if back[d] >= 1.0 {
                lamda[d] = 0.0;
                shift[d] += 1;
                inside = false;
            } else if back[d] < 0.0 {
                lamda[d] += step;
                inside = false;
            }
        }
        if inside {
            return pos;
        }
        step *= 2.0;
    }
}

/// Stops every rank with the same message if any rank passes an atom with a bad position.
fn stop_on_bad_position(comm: &CommResource, atoms: &Atom, bad: Option<usize>) {
    let (rank, size) = (comm.rank(), comm.size());
    let owner = comm.all_reduce_min_f64(f64::from(if bad.is_some() { rank } else { size }));
    if owner == f64::from(size) {
        return;
    }
    let (tag, pos) = match bad {
        Some(i) if f64::from(rank) == owner => (atoms.tag[i], atoms.pos[i].map(to_f64)),
        _ => (0, [0.0; 3]),
    };
    let tag = comm.all_reduce_sum_f64(f64::from(tag));
    let pos = pos.map(|x| comm.all_reduce_sum_f64(x));
    panic!(
        "position {pos:?} of particle {tag} on rank {owner} is not finite, or too far away to be \
         wrapped into the periodic domain"
    );
}

/// Wrap local atoms across periodic faces and remove out-of-bounds atoms on non-periodic axes.
///
/// Stops all ranks if a position is not finite on any axis, or too far away on a periodic one.
pub fn pbc(
    mut atoms: ResMut<Atom>,
    domain: Res<Domain>,
    registry: Res<AtomDataRegistry>,
    mut comm_state: ResMut<CurrentState<CommState>>,
    comm: Res<CommResource>,
) {
    let bad = wrap_or_remove(&mut atoms, &domain, &registry, &mut comm_state);
    stop_on_bad_position(&comm, &atoms, bad);
}

/// Applies [`pbc`] to the local atoms, up to the first one with a bad position.
fn wrap_or_remove(
    atoms: &mut Atom,
    domain: &Domain,
    registry: &AtomDataRegistry,
    comm_state: &mut CurrentState<CommState>,
) -> Option<usize> {
    let mut local = atoms.pos[..atoms.nlocal as usize].iter();
    if let Some(i) = local.position(|pos| !pos.iter().all(|x| x.is_finite())) {
        return Some(i);
    }

    let low = domain.boundaries_low;
    let high = domain.boundaries_high;
    let periodic = domain.periodic_flags();

    if domain.triclinic {
        return pbc_triclinic(atoms, domain, registry, comm_state);
    }

    if periodic[0] && periodic[1] && periodic[2] {
        for i in 0..atoms.nlocal as usize {
            for d in 0..3 {
                let Some((new_pos, delta)) = wrap_real(atoms.pos[i][d], low[d], high[d]) else {
                    return Some(i);
                };
                atoms.pos[i][d] = new_pos;
                atoms.image[i][d] += delta;
            }
        }
    } else {
        let mut removed = 0u64;
        'outer: for i in (0..atoms.nlocal as usize).rev() {
            for d in 0..3 {
                let coord = to_f64(atoms.pos[i][d]);
                if periodic[d] {
                    let Some((new_pos, delta)) = wrap_real(atoms.pos[i][d], low[d], high[d]) else {
                        return Some(i);
                    };
                    atoms.pos[i][d] = new_pos;
                    atoms.image[i][d] += delta;
                } else if coord < low[d] || coord >= high[d] {
                    crate::ParticleStore::new(atoms, registry)
                        .swap_remove(i)
                        .expect("pbc found misaligned particle columns");
                    removed += 1;
                    continue 'outer;
                }
            }
        }
        if removed > 0 {
            atoms.removed += removed;
            comm_state.0 = CommState::FullRebuild;
        }
    }
    None
}

fn pbc_triclinic(
    atoms: &mut Atom,
    domain: &Domain,
    registry: &AtomDataRegistry,
    comm_state: &mut CurrentState<CommState>,
) -> Option<usize> {
    let periodic = domain.periodic_flags();
    let bvel = domain.boundary_vel;
    let mut removed = 0u64;

    'outer: for i in (0..atoms.nlocal as usize).rev() {
        let pr = atoms.pos[i];
        let mut lam = domain.x2lamda([to_f64(pr[0]), to_f64(pr[1]), to_f64(pr[2])]);
        let mut delta = [0i32; 3];
        for d in 0..3 {
            if periodic[d] {
                let Some((wrapped, shift)) = wrap_periodic(lam[d], 0.0, 1.0) else {
                    return Some(i);
                };
                lam[d] = wrapped;
                delta[d] = shift;
            } else if lam[d] < 0.0 || lam[d] >= 1.0 {
                crate::ParticleStore::new(atoms, registry)
                    .swap_remove(i)
                    .expect("triclinic pbc found misaligned particle columns");
                removed += 1;
                continue 'outer;
            }
        }
        atoms.pos[i] = wrapped_position(domain, lam, &mut delta);
        for (img, d) in atoms.image[i].iter_mut().zip(delta) {
            *img += d;
        }
        // Lees–Edwards streaming-velocity remap on y-face crossings.
        if delta[1] != 0 {
            let s = f64::from(delta[1]);
            atoms.vel[i][0] -= (s * bvel[0]) as Real;
            atoms.vel[i][1] -= (s * bvel[1]) as Real;
            atoms.vel[i][2] -= (s * bvel[2]) as Real;
        }
    }

    if removed > 0 {
        atoms.removed += removed;
        comm_state.0 = CommState::FullRebuild;
    }
    None
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::SingleProcessComm;

    fn make_comm(decomp: [i32; 3], pos: [i32; 3]) -> SingleProcessComm {
        let mut c = SingleProcessComm::new();
        c.set_processor_grid(decomp, pos);
        c
    }

    struct TestComm {
        size: i32,
        rank: i32,
        decomp: [i32; 3],
        pos: [i32; 3],
    }

    impl TestComm {
        fn new(size: i32, rank: i32, decomp: [i32; 3], pos: [i32; 3]) -> Self {
            Self {
                size,
                rank,
                decomp,
                pos,
            }
        }
    }

    impl CommBackend for TestComm {
        fn rank(&self) -> i32 {
            self.rank
        }

        fn size(&self) -> i32 {
            self.size
        }

        fn processor_decomposition(&self) -> [i32; 3] {
            self.decomp
        }

        fn processor_position(&self) -> [i32; 3] {
            self.pos
        }

        fn set_processor_grid(&mut self, decomp: [i32; 3], position: [i32; 3]) {
            self.decomp = decomp;
            self.pos = position;
        }

        fn all_reduce_sum_f64(&self, local: f64) -> f64 {
            local
        }

        fn all_reduce_min_f64(&self, local: f64) -> f64 {
            local
        }

        fn barrier(&self) {}

        fn send_f64(&self, _dest: i32, _buf: &[f64]) {
            unreachable!("TestComm point-to-point is not used in domain tests");
        }

        fn recv_f64(&self, _source: i32) -> Vec<f64> {
            unreachable!("TestComm point-to-point is not used in domain tests");
        }

        fn recv_f64_any(&self) -> Vec<f64> {
            unreachable!("TestComm point-to-point is not used in domain tests");
        }

        fn sendrecv_f64(&self, _dest: i32, _send_buf: &[f64], _source: i32) -> Vec<f64> {
            unreachable!("TestComm point-to-point is not used in domain tests");
        }

        fn sendrecv_f64_into(
            &self,
            _dest: i32,
            _send_buf: &[f64],
            _source: i32,
            _recv_buf: &mut [f64],
        ) {
            unreachable!("TestComm point-to-point is not used in domain tests");
        }

        fn sendrecv_batch_f64_into(&self, _ops: &mut [crate::SendRecvOp<'_>]) {
            unreachable!("TestComm point-to-point is not used in domain tests");
        }
    }

    #[test]
    fn balanced_planes_equalizes_a_skewed_distribution() {
        // 10 bins over [0,10]; all mass piled in the left 3 bins (30,30,40 = 100).
        // Equal-volume split would put the plane at x=5 (0 particles right!);
        // the load-balanced plane must put ~50 particles each side.
        let mut hist = vec![0.0; 10];
        hist[0] = 30.0;
        hist[1] = 30.0;
        hist[2] = 40.0;
        let planes = balanced_planes(&hist, 0.0, 10.0, 2);
        assert_eq!(planes.len(), 3);
        assert_eq!(planes[0], 0.0);
        assert_eq!(planes[2], 10.0);
        // cum hits 50 inside bin 1: 30 + 20/30 of bin 1 -> x = 1 + 0.6667.
        assert!((planes[1] - 1.6667).abs() < 0.01, "plane = {}", planes[1]);
        // particle count left of the plane must be ~half the total.
        let left: f64 = (0..10)
            .map(|b| {
                let (bl, bh) = (b as f64, b as f64 + 1.0);
                if bh <= planes[1] {
                    hist[b]
                } else if bl >= planes[1] {
                    0.0
                } else {
                    hist[b] * (planes[1] - bl)
                }
            })
            .sum();
        assert!((left - 50.0).abs() < 1e-6, "left = {left}");
    }

    #[test]
    fn rebalance_x_conserves_the_global_atom_set() {
        let px = 4usize;
        let (lo, hi) = (0.0f64, 40.0f64);
        let n: u32 = 1000;
        let nbins = 200usize;

        let mut atoms = Atom::new();
        for i in 0..n {
            let u = (i as f64 + 0.5) / n as f64;
            let x = lo + (hi - lo) * u * u;
            let y = (i % 10) as f64 / 10.0 + 0.005;
            let z = (i % 7) as f64 / 7.0 + 0.005;
            atoms.push_test_atom(i, [x, y, z], 0.1, 1.0);
        }
        atoms.nlocal = n;
        atoms.natoms = n as u64;

        let before: std::collections::HashMap<u32, [Real; 3]> = (0..n as usize)
            .map(|i| (atoms.tag[i], atoms.pos[i]))
            .collect();
        let global_count = n as usize;

        let mut hist = vec![0.0; nbins];
        for pos in &atoms.pos[..n as usize] {
            hist[((to_f64(pos[0]) - lo) / (hi - lo) * nbins as f64) as usize] += 1.0;
        }
        let planes = balanced_planes(&hist, lo, hi, px);
        let mut sub_lo = vec![0.0f64; px];
        let mut sub_hi = vec![0.0f64; px];
        for r in 0..px {
            let comm = make_comm([px as i32, 1, 1], [r as i32, 0, 0]);
            let config = DomainConfig {
                x_low: lo,
                x_high: hi,
                y_low: 0.0,
                y_high: 1.0,
                z_low: 0.0,
                z_high: 1.0,
                ..Default::default()
            };
            let mut domain = decompose_domain(&config, &comm);
            set_x_borders(&mut domain, [planes[r], planes[r + 1]]);
            sub_lo[r] = domain.sub_domain_low[0];
            sub_hi[r] = domain.sub_domain_high[0];
            assert!(
                domain.bounds_changed,
                "new borders must flag bounds_changed so the following Exchange re-migrates atoms",
            );
        }

        assert_eq!(sub_lo[0], lo, "rank 0 must start at the global low edge");
        assert_eq!(
            sub_hi[px - 1],
            hi,
            "last rank must end at the global high edge"
        );
        for r in 0..px - 1 {
            assert_eq!(
                sub_hi[r],
                sub_lo[r + 1],
                "ranks {r}/{} subdomains must be contiguous (no gap/overlap)",
                r + 1,
            );
        }

        let mut owned: Vec<Vec<usize>> = vec![Vec::new(); px];
        for i in 0..n as usize {
            let x = to_f64(atoms.pos[i][0]);
            let mut owners = 0;
            for r in 0..px {
                if x >= sub_lo[r] && x < sub_hi[r] {
                    owned[r].push(i);
                    owners += 1;
                }
            }
            assert_eq!(
                owners, 1,
                "atom tag {} (x={x}) has {owners} owners after rebalance (0 = lost, >1 = duplicated)",
                atoms.tag[i],
            );
        }

        let total_owned: usize = owned.iter().map(|v| v.len()).sum();
        assert_eq!(
            total_owned, global_count,
            "particle count changed across rebalance (lost or duplicated atoms)",
        );

        let mut after: std::collections::HashMap<u32, [Real; 3]> = std::collections::HashMap::new();
        for rank_atoms in &owned {
            for &i in rank_atoms {
                let prev = after.insert(atoms.tag[i], atoms.pos[i]);
                assert!(
                    prev.is_none(),
                    "atom tag {} owned by two ranks",
                    atoms.tag[i]
                );
            }
        }
        assert_eq!(
            after.len(),
            before.len(),
            "atom id set size changed across rebalance"
        );
        for (tag, pos) in &before {
            assert_eq!(
                after.get(tag),
                Some(pos),
                "atom tag {tag} was lost or its position was disturbed by rebalance",
            );
        }

        let ideal = global_count as f64 / px as f64;
        let max_after = owned.iter().map(|v| v.len()).max().unwrap() as f64;
        let mut uniform = vec![0usize; px];
        for i in 0..n as usize {
            let x = to_f64(atoms.pos[i][0]);
            let r = (((x - lo) / (hi - lo) * px as f64).floor() as usize).min(px - 1);
            uniform[r] += 1;
        }
        let max_uniform = *uniform.iter().max().unwrap() as f64;
        assert!(
            max_after < max_uniform,
            "rebalance did not improve balance (uniform max {max_uniform}, rebalanced max {max_after})",
        );
        assert!(
            max_after <= 1.5 * ideal,
            "rebalanced load still far from even (max {max_after}, ideal {ideal})",
        );
    }

    #[test]
    fn cartesian_single_proc_full_domain() {
        let config = DomainConfig {
            x_low: 0.0,
            x_high: 10.0,
            y_low: 0.0,
            y_high: 5.0,
            z_low: 0.0,
            z_high: 2.0,
            boundary_x: BoundaryType::Periodic,
            boundary_y: BoundaryType::Fixed,
            boundary_z: BoundaryType::Periodic,
            ..Default::default()
        };
        let comm = make_comm([1, 1, 1], [0, 0, 0]);
        let domain = decompose_domain(&config, &comm);

        assert_eq!(domain.boundaries_low, [0.0, 0.0, 0.0]);
        assert_eq!(domain.boundaries_high, [10.0, 5.0, 2.0]);
        assert_eq!(domain.sub_domain_low, [0.0, 0.0, 0.0]);
        assert_eq!(domain.sub_domain_high, [10.0, 5.0, 2.0]);
        assert!(domain.is_periodic(0));
        assert!(!domain.is_periodic(1));
        assert!(domain.is_periodic(2));
        assert!((domain.volume - 100.0).abs() < 1e-10);
    }

    #[test]
    fn cartesian_multi_proc_subdivides() {
        let config = DomainConfig {
            x_low: 0.0,
            x_high: 10.0,
            y_low: 0.0,
            y_high: 10.0,
            z_low: 0.0,
            z_high: 10.0,
            ..Default::default()
        };
        // Simulate proc at position (1,0,0) in a 2x1x1 decomposition
        let comm = make_comm([2, 1, 1], [1, 0, 0]);
        let domain = decompose_domain(&config, &comm);

        assert!((domain.sub_domain_low[0] - 5.0).abs() < 1e-10);
        assert!((domain.sub_domain_high[0] - 10.0).abs() < 1e-10);
        assert!((domain.sub_length[0] - 5.0).abs() < 1e-10);
    }

    #[test]
    fn shrink_wrap_multi_rank_is_validation_error() {
        let config = DomainConfig {
            boundary_z: BoundaryType::ShrinkWrap,
            ..Default::default()
        };
        let comm = TestComm::new(2, 0, [2, 1, 1], [0, 0, 0]);

        let err = validate_domain_config(&config, &comm).unwrap_err();

        assert_eq!(err, DomainValidationError::ShrinkWrapWithMpi { ranks: 2 });
        let msg = err.to_string();
        assert!(msg.contains("shrink-wrap"), "{msg}");
        assert!(msg.contains("MPI rank count 2"), "{msg}");
    }

    #[test]
    fn shrink_wrap_single_rank_setup_is_valid() {
        let config = DomainConfig {
            x_low: -1.0,
            x_high: 3.0,
            boundary_z: BoundaryType::ShrinkWrap,
            shrink_wrap_padding: 0.25,
            ..Default::default()
        };
        let comm = make_comm([1, 1, 1], [0, 0, 0]);

        let domain = try_decompose_domain(&config, &comm).unwrap();

        assert_eq!(domain.boundary_type[2], BoundaryType::ShrinkWrap);
        assert_eq!(domain.shrink_wrap_padding, 0.25);
        assert_eq!(domain.sub_domain_low, [-1.0, 0.0, 0.0]);
        assert_eq!(domain.sub_domain_high, [3.0, 1.0, 1.0]);
    }

    #[test]
    fn fixed_and_periodic_multi_rank_setup_remains_valid() {
        let config = DomainConfig {
            x_low: 0.0,
            x_high: 12.0,
            boundary_x: BoundaryType::Periodic,
            boundary_y: BoundaryType::Fixed,
            boundary_z: BoundaryType::Periodic,
            ..Default::default()
        };
        let comm = TestComm::new(3, 1, [3, 1, 1], [1, 0, 0]);

        let domain = try_decompose_domain(&config, &comm).unwrap();

        assert_eq!(
            domain.boundary_type,
            [
                BoundaryType::Periodic,
                BoundaryType::Fixed,
                BoundaryType::Periodic
            ],
        );
        assert_eq!(domain.sub_domain_low, [4.0, 0.0, 0.0]);
        assert_eq!(domain.sub_domain_high, [8.0, 1.0, 1.0]);
    }

    // ── Boundary type tests ────────────────────────────────────────────────

    #[test]
    fn boundary_types_array() {
        let config = DomainConfig {
            boundary_x: BoundaryType::Periodic,
            boundary_y: BoundaryType::Fixed,
            boundary_z: BoundaryType::ShrinkWrap,
            ..Default::default()
        };
        let types = config.boundary_types();
        assert_eq!(
            types,
            [
                BoundaryType::Periodic,
                BoundaryType::Fixed,
                BoundaryType::ShrinkWrap
            ]
        );
    }

    #[test]
    fn shrink_wrap_decomposition() {
        let config = DomainConfig {
            x_low: 0.0,
            x_high: 10.0,
            y_low: 0.0,
            y_high: 10.0,
            z_low: 0.0,
            z_high: 20.0,
            boundary_z: BoundaryType::ShrinkWrap,
            ..Default::default()
        };
        let comm = make_comm([1, 1, 1], [0, 0, 0]);
        let domain = decompose_domain(&config, &comm);

        assert!(domain.is_periodic(0));
        assert!(domain.is_periodic(1));
        assert!(!domain.is_periodic(2));
        assert!(!domain.is_shrink_wrap(0));
        assert!(!domain.is_shrink_wrap(1));
        assert!(domain.is_shrink_wrap(2));
        assert_eq!(domain.boundary_type[2], BoundaryType::ShrinkWrap);
    }

    #[test]
    fn toml_parse_boundary_types() {
        let toml_str = r#"
            x_low = 0.0
            x_high = 1.0
            y_low = 0.0
            y_high = 1.0
            z_low = 0.0
            z_high = 1.0
            boundary_x = "periodic"
            boundary_y = "fixed"
            boundary_z = "shrink-wrap"
        "#;
        let config: DomainConfig = toml::from_str(toml_str).unwrap();
        let types = config.boundary_types();
        assert_eq!(
            types,
            [
                BoundaryType::Periodic,
                BoundaryType::Fixed,
                BoundaryType::ShrinkWrap
            ]
        );
    }

    // ── Shrink-wrap update tests ────────────────────────────────────────────

    // ── Shrink-wrap system tests ───────────────────────────────────────────

    #[test]
    fn shrink_wrap_expands_to_atom_positions() {
        let mut domain = Domain::new();
        domain.boundaries_low = [0.0, 0.0, 0.0];
        domain.boundaries_high = [10.0, 10.0, 10.0];
        domain.sub_domain_low = [0.0, 0.0, 0.0];
        domain.sub_domain_high = [10.0, 10.0, 10.0];
        domain.size = [10.0, 10.0, 10.0];
        domain.sub_length = [10.0, 10.0, 10.0];
        domain.boundary_type = [
            BoundaryType::Periodic,
            BoundaryType::Periodic,
            BoundaryType::ShrinkWrap,
        ];
        domain.shrink_wrap_padding = 0.5;

        let positions = vec![[1.0, 2.0, 3.0], [5.0, 5.0, 8.0], [9.0, 1.0, 1.0]];

        let changed = super::shrink_wrap_update(&mut domain, &positions, 3);
        assert!(changed);
        // z bounds should wrap to [min_z - padding, max_z + padding] = [1.0 - 0.5, 8.0 + 0.5]
        assert!((domain.boundaries_low[2] - 0.5).abs() < 1e-10);
        assert!((domain.boundaries_high[2] - 8.5).abs() < 1e-10);
        // x and y should be unchanged (not shrink-wrap)
        assert!((domain.boundaries_low[0] - 0.0).abs() < 1e-10);
        assert!((domain.boundaries_high[0] - 10.0).abs() < 1e-10);
        assert!(domain.bounds_changed);
    }

    #[test]
    fn shrink_wrap_no_change_when_within_tolerance() {
        // Set bounds to exactly match what shrink_wrap would compute:
        // z positions are [3.0, 8.0, 1.0], so min=1.0, max=8.0
        // With padding=0.5: low=0.5, high=8.5
        let mut domain = Domain::new();
        domain.boundaries_low = [0.0, 0.0, 0.5];
        domain.boundaries_high = [10.0, 10.0, 8.5];
        domain.sub_domain_low = [0.0, 0.0, 0.5];
        domain.sub_domain_high = [10.0, 10.0, 8.5];
        domain.size = [10.0, 10.0, 8.0];
        domain.sub_length = [10.0, 10.0, 8.0];
        domain.boundary_type = [
            BoundaryType::Periodic,
            BoundaryType::Periodic,
            BoundaryType::ShrinkWrap,
        ];
        domain.shrink_wrap_padding = 0.5;
        domain.bounds_changed = false;

        let positions = vec![[1.0, 2.0, 3.0], [5.0, 5.0, 8.0], [9.0, 1.0, 1.0]];

        let changed = super::shrink_wrap_update(&mut domain, &positions, 3);
        assert!(!changed);
        assert!(!domain.bounds_changed);
    }

    #[test]
    fn shrink_wrap_no_atoms_is_noop() {
        let mut domain = Domain::new();
        domain.boundary_type = [
            BoundaryType::ShrinkWrap,
            BoundaryType::ShrinkWrap,
            BoundaryType::ShrinkWrap,
        ];
        domain.bounds_changed = false;
        let positions: Vec<[f64; 3]> = vec![];

        let changed = super::shrink_wrap_update(&mut domain, &positions, 0);
        assert!(!changed);
    }

    #[test]
    fn shrink_wrap_all_axes() {
        let mut domain = Domain::new();
        domain.boundaries_low = [0.0, 0.0, 0.0];
        domain.boundaries_high = [100.0, 100.0, 100.0];
        domain.sub_domain_low = [0.0, 0.0, 0.0];
        domain.sub_domain_high = [100.0, 100.0, 100.0];
        domain.size = [100.0, 100.0, 100.0];
        domain.sub_length = [100.0, 100.0, 100.0];
        domain.boundary_type = [
            BoundaryType::ShrinkWrap,
            BoundaryType::ShrinkWrap,
            BoundaryType::ShrinkWrap,
        ];
        domain.shrink_wrap_padding = 1.0;

        let positions = vec![[10.0, 20.0, 30.0], [50.0, 60.0, 70.0]];

        let changed = super::shrink_wrap_update(&mut domain, &positions, 2);
        assert!(changed);
        // x: [10-1, 50+1] = [9, 51]
        assert!((domain.boundaries_low[0] - 9.0).abs() < 1e-10);
        assert!((domain.boundaries_high[0] - 51.0).abs() < 1e-10);
        // y: [20-1, 60+1] = [19, 61]
        assert!((domain.boundaries_low[1] - 19.0).abs() < 1e-10);
        assert!((domain.boundaries_high[1] - 61.0).abs() < 1e-10);
        // z: [30-1, 70+1] = [29, 71]
        assert!((domain.boundaries_low[2] - 29.0).abs() < 1e-10);
        assert!((domain.boundaries_high[2] - 71.0).abs() < 1e-10);
        // Derived fields should be updated
        assert!((domain.size[0] - 42.0).abs() < 1e-10);
        assert!((domain.volume - 42.0 * 42.0 * 42.0).abs() < 1e-6);
    }

    #[test]
    fn shrink_wrap_uses_ghost_cutoff_fallback() {
        let mut domain = Domain::new();
        domain.boundaries_low = [0.0, 0.0, 0.0];
        domain.boundaries_high = [10.0, 10.0, 10.0];
        domain.sub_domain_low = [0.0, 0.0, 0.0];
        domain.sub_domain_high = [10.0, 10.0, 10.0];
        domain.size = [10.0, 10.0, 10.0];
        domain.sub_length = [10.0, 10.0, 10.0];
        domain.boundary_type = [
            BoundaryType::Periodic,
            BoundaryType::Periodic,
            BoundaryType::ShrinkWrap,
        ];
        domain.shrink_wrap_padding = 0.0; // no explicit padding
        domain.ghost_cutoff = 2.0; // should use this as fallback

        let positions = vec![[5.0, 5.0, 5.0]];
        super::shrink_wrap_update(&mut domain, &positions, 1);
        // z bounds: [5.0 - 2.0, 5.0 + 2.0] = [3.0, 7.0]
        assert!((domain.boundaries_low[2] - 3.0).abs() < 1e-10);
        assert!((domain.boundaries_high[2] - 7.0).abs() < 1e-10);
    }

    // ── Triclinic / lamda tests ─────────────────────────────────────────────

    fn tilted_domain() -> Domain {
        let mut d = Domain::new();
        d.boundaries_low = [0.0, 0.0, 0.0];
        d.boundaries_high = [4.0, 3.0, 2.0];
        d.size = [4.0, 3.0, 2.0];
        d.sub_domain_low = [0.0, 0.0, 0.0];
        d.sub_domain_high = [4.0, 3.0, 2.0];
        d.sub_length = [4.0, 3.0, 2.0];
        d.triclinic = true;
        d.tilt = [1.2, 0.0, 0.0]; // xy tilt
        d
    }

    #[test]
    fn lamda_roundtrip_with_tilt() {
        let d = tilted_domain();
        for &r in &[[0.3, 0.7, 0.9], [3.9, 2.9, 0.1], [2.0, 1.5, 1.0]] {
            let lam = d.x2lamda(r);
            let back = d.lamda2x(lam);
            for k in 0..3 {
                assert!(
                    (back[k] - r[k]).abs() < 1e-12,
                    "roundtrip {:?} -> {:?}",
                    r,
                    back
                );
            }
        }
        // A point on the y-high face maps to lamda y = 1.
        let lam = d.x2lamda([1.2, 3.0, 0.0]);
        assert!((lam[1] - 1.0).abs() < 1e-12);
        assert!((lam[0] - 0.0).abs() < 1e-12); // x - xy*λy = 1.2 - 1.2*1 = 0 -> λx = 0
    }

    #[test]
    fn triclinic_pbc_wraps_and_remaps_velocity() {
        let mut d = tilted_domain();
        d.boundary_vel = [5.0, 0.0, 0.0]; // Δv = γ̇·Ly streaming jump

        let mut atoms = Atom::new();
        // Atom just above the y-high face (λy ≈ 1.01) → should wrap down by b=(xy,Ly,0)
        // and have vx reduced by Δv (crossing to the slower bottom edge).
        atoms.push_test_atom(0, [2.0, 3.03, 1.0], 0.1, 1.0);
        atoms.vel[0] = [7.0, 0.0, 0.0];
        atoms.nlocal = 1;
        atoms.natoms = 1;

        let registry = AtomDataRegistry::new();
        let mut cs = CurrentState(CommState::FullRebuild);
        pbc_triclinic(&mut atoms, &d, &registry, &mut cs);

        // Position tolerance is precision-aware: under mixed/single, pos is stored
        // as f32 so the f64 wrap result round-trips with ~1e-7 error.
        let pos_tol = if cfg!(feature = "precision-double") {
            1e-9
        } else {
            1e-4
        };
        // y wrapped down by Ly = 3.0
        assert!(
            (atoms.pos[0][1] - 0.03).abs() < pos_tol,
            "y={}",
            atoms.pos[0][1]
        );
        // x shifted by -xy = -1.2 (the tilt carried by the b lattice vector)
        assert!(
            (atoms.pos[0][0] - 0.8).abs() < pos_tol,
            "x={}",
            atoms.pos[0][0]
        );
        // velocity remapped: vx -= Δv
        assert!(
            (atoms.vel[0][0] - 2.0).abs() < 1e-12,
            "vx={}",
            atoms.vel[0][0]
        );
        assert_eq!(atoms.image[0][1], 1);
    }

    #[test]
    fn atoms_removed_at_a_fixed_face_are_counted_in_both_box_shapes() {
        for triclinic in [false, true] {
            let mut domain = tilted_domain();
            domain.triclinic = triclinic;
            domain.boundary_type[2] = BoundaryType::Fixed;
            let mut atoms = Atom::new();
            for (tag, z) in [-0.1, 0.5, 1.0e3].into_iter().enumerate() {
                atoms.push_test_atom(tag as u32, [1.0, 1.0, z], 0.1, 1.0);
            }
            atoms.nlocal = 3;
            let mut app = App::new();
            app.add_resource(atoms)
                .add_resource(domain)
                .add_resource(AtomDataRegistry::new())
                .add_resource(CommResource(Box::new(SingleProcessComm::new())))
                .add_resource(CurrentState(CommState::FullRebuild))
                .add_update_system(pbc, ParticleSimScheduleSet::PreExchange);
            app.organize_systems();
            for _ in 0..2 {
                app.run();
                let atoms = app.get_resource_ref::<Atom>().unwrap();
                assert_eq!((atoms.nlocal, atoms.removed), (1, 2), "{triclinic}");
            }
        }
    }

    #[test]
    fn domain_update_derived() {
        let mut domain = Domain::new();
        domain.boundaries_low = [0.0, 0.0, 0.0];
        domain.boundaries_high = [5.0, 10.0, 20.0];
        domain.sub_domain_low = [0.0, 0.0, 0.0];
        domain.sub_domain_high = [5.0, 10.0, 20.0];
        domain.update_derived();

        assert!((domain.size[0] - 5.0).abs() < 1e-10);
        assert!((domain.size[1] - 10.0).abs() < 1e-10);
        assert!((domain.size[2] - 20.0).abs() < 1e-10);
        assert!((domain.volume - 1000.0).abs() < 1e-10);
    }

    #[test]
    fn wrap_periodic_handles_multi_box_and_sub_ulp() {
        let (pos, delta) = wrap_periodic(25.5, 0.0, 10.0).unwrap();
        assert!((pos - 5.5).abs() < 1e-12);
        assert_eq!(delta, 2);

        let (pos, delta) = wrap_periodic(-22.5, 0.0, 10.0).unwrap();
        assert!((pos - 7.5).abs() < 1e-12);
        assert_eq!(delta, -3);

        let (pos, delta) = wrap_periodic(-1e-20, 0.0, 10.0).unwrap();
        assert!(
            (0.0..10.0).contains(&pos),
            "wrapped pos out of range: {pos}"
        );
        assert_eq!(delta, 0);
    }

    #[test]
    fn wrap_periodic_refuses_positions_without_a_box_count() {
        for pos in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1e30, -1e30] {
            assert_eq!(wrap_periodic(pos, 0.0, 10.0), None, "{pos}");
        }
        assert_eq!(wrap_periodic(2e10, 0.0, 10.0), Some((0.0, 2_000_000_000)));
    }

    #[test]
    fn rebalance_x_zero_nbins_does_not_panic() {
        let mut atoms = Atom::new();
        atoms.push_test_atom(0, [2.0, 0.5, 0.5], 0.1, 1.0);
        atoms.nlocal = 1;
        let comm = make_comm([2, 1, 1], [0, 0, 0]);
        let config = DomainConfig {
            x_low: 0.0,
            x_high: 10.0,
            ..Default::default()
        };
        let mut domain = decompose_domain(&config, &comm);
        rebalance_x(&atoms, &mut domain, &comm, 0);
        assert!(domain.bounds_changed);
        assert_eq!(domain.sub_domain_low[0], 0.0);
    }

    /// Domains of all ranks of a grid, with borders that are not round numbers.
    pub(crate) fn grid_domains(
        grid: [i32; 3],
        low: [f64; 3],
        high: [f64; 3],
        tilt: [f64; 3],
    ) -> Vec<Domain> {
        let config = DomainConfig {
            x_low: low[0],
            x_high: high[0],
            y_low: low[1],
            y_high: high[1],
            z_low: low[2],
            z_high: high[2],
            ..Default::default()
        };
        let mut domains = Vec::new();
        for x in 0..grid[0] {
            for y in 0..grid[1] {
                for z in 0..grid[2] {
                    let mut domain = decompose_domain(&config, &make_comm(grid, [x, y, z]));
                    domain.triclinic = tilt != [0.0; 3];
                    domain.tilt = tilt;
                    domains.push(domain);
                }
            }
        }
        domains
    }

    #[test]
    fn a_border_belongs_to_the_upper_rank_and_the_upper_face_to_none() {
        let domains = grid_domains([3, 1, 1], [0.1; 3], [0.8; 3], [0.0; 3]);
        let owners = |x: f64, y: f64| {
            let owns = |domain: &&Domain| domain.owns([x, y, 0.5]);
            domains.iter().filter(owns).count()
        };
        for (lower, upper) in domains.iter().zip(&domains[1..]) {
            let border = upper.sub_domain_low[0];
            assert!(upper.owns([border, 0.1, 0.1]) && !lower.owns([border, 0.1, 0.1]));
            let below = border.next_down();
            assert!(lower.owns([below, 0.1, 0.1]) && !upper.owns([below, 0.1, 0.1]));
        }
        assert!(domains[0].owns([0.1; 3]));
        assert!(domains[2].owns([0.8_f64.next_down(); 3]));
        for outside in [0.1_f64.next_down(), 0.8, 0.9, f64::INFINITY, f64::NAN] {
            assert_eq!(
                (owners(outside, 0.5), owners(0.5, outside)),
                (0, 0),
                "{outside}"
            );
        }
        assert_eq!(domains[0].owns_along([0.8, 0.5, 0.8]), [false, true, false]);
    }

    /// Stored positions next to borders and faces, in straight and tilted boxes.
    #[test]
    #[cfg_attr(miri, ignore = "many cases; too slow under Miri")]
    fn every_wrapped_position_has_exactly_one_owner() {
        let (low, high) = ([-0.3, 0.7, 0.0], [0.6, 1.9, 1.0]);
        for tilt in [[0.0; 3], [0.3, -0.1, 0.2]] {
            for grid in [[1, 1, 1], [3, 1, 1], [2, 3, 1], [1, 2, 4]] {
                let domains = grid_domains(grid, low, high, tilt);
                let steps = [-1e-3, -1e-7, -1e-17, 0.0, 1e-17, 1e-7, 1e-3];
                let ends = |n: i32| {
                    let ends = (0..=n).map(move |k| f64::from(k) / f64::from(n));
                    ends.flat_map(move |end| steps.map(|step| end + step))
                };
                for x in ends(grid[0]) {
                    for y in ends(grid[1]) {
                        for z in ends(grid[2]) {
                            let start = domains[0].lamda2x([x, y, z]).map(|x| x as Real);
                            let mut atoms = Atom::new();
                            atoms.push_test_atom(0, start.map(f64::from), 0.1, 1.0);
                            atoms.nlocal = 1;
                            let registry = AtomDataRegistry::new();
                            let mut state = CurrentState(CommState::FullRebuild);
                            let bad =
                                wrap_or_remove(&mut atoms, &domains[0], &registry, &mut state);
                            assert_eq!((bad, atoms.nlocal), (None, 1));
                            let pos = atoms.pos[0].map(to_f64);
                            let owners = domains.iter().filter(|domain| domain.owns(pos));
                            assert_eq!(owners.count(), 1, "{grid:?} {tilt:?} {start:?} {pos:?}");
                        }
                    }
                }
            }
        }
    }

    /// Every particle must reach its new owner with one hop, whatever the borders were and should be.
    #[test]
    #[cfg_attr(miri, ignore = "many cases; too slow under Miri")]
    fn limited_planes_keep_every_particle_within_one_hop() {
        let mut state = 7_u64;
        let mut random = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1_u64 << 31) as f64
        };
        let (lo, hi, width, margin) = (-3.0, 7.0, 0.05, 1e-6);
        let (mut moved, mut reached) = (0, 0);
        for case in 0..20_000 {
            let px = 2 + case % 7;
            let periodic = case % 3 > 0;
            let mut borders = |squeeze: f64| {
                let start = random() * (1.0 - squeeze);
                let mut planes: Vec<f64> =
                    (0..px - 1).map(|_| start + squeeze * random()).collect();
                planes.sort_by(f64::total_cmp);
                let room = hi - lo - px as f64 * width;
                let mut all = vec![lo];
                all.extend((1..px).map(|k| lo + k as f64 * width + planes[k - 1] * room));
                all.push(hi);
                all
            };
            let (old, target) = (borders(1.0), borders([1.0, 0.1, 0.0][case % 3]));
            // Some ranks are empty; the particles of others are slightly outside their borders.
            let extents: Vec<Option<[f64; 2]>> = (0..px)
                .map(|k| {
                    let span = old[k + 1] - old[k];
                    let inside = [random(), random()].map(|x| old[k] + x * span);
                    let out = 0.4 * width * random();
                    let ends = match (random() * 4.0) as u32 {
                        0 => return None,
                        1 => [old[k] - out, inside[0]],
                        2 => [inside[1], old[k + 1] + out],
                        _ => [inside[0].min(inside[1]), inside[0].max(inside[1])],
                    };
                    let kept = |x: f64| if periodic { x } else { x.clamp(lo, hi - 1e-9) };
                    Some(ends.map(kept))
                })
                .collect();
            let new = limited_planes(&old, &target, &extents, width, margin, periodic);
            assert_eq!((new[0], new[px]), (lo, hi));
            for k in 0..px {
                assert!(new[k + 1] - new[k] > 0.99 * width, "{case}: {new:?}");
                // The exchange may see a particle on either side of where the balancer saw it.
                let ends = extents[k].iter().flatten();
                for x in ends.flat_map(|x| [x - 0.9 * margin, *x, x + 0.9 * margin]) {
                    let x = if periodic {
                        lo + (x - lo).rem_euclid(hi - lo)
                    } else {
                        x.clamp(lo, hi.next_down())
                    };
                    let here = [new[k], new[k + 1]];
                    let way = crate::comm::direction(x, here, hi - lo, periodic, px);
                    let to = (k as i32 + way).rem_euclid(px as i32) as usize;
                    assert!(
                        new[to] <= x && x < new[to + 1],
                        "{case}: {x} {old:?} {new:?}"
                    );
                }
            }
            moved += usize::from(new != old);
            reached += usize::from(new.iter().zip(&target).all(|(a, b)| (a - b).abs() < 1e-6));
        }
        assert!(
            moved > 15_000 && reached > 1_000,
            "{moved} moved, {reached} reached"
        );
    }
}
