# SOIL Scientific Validation

This document is restricted to physical/scientific validation: every entry below
compares a SOIL run with an **analytical result, an empirical reference, a
published model, or another code**. Numerical convergence, reproducibility, MPI
correctness, API contracts, and build/precision gates are tracked separately in
[`VERIFICATION.md`](VERIFICATION.md).

The intent is to be useful *and* honest, following the DIRT ledger's standard:
each entry states its evidence tier, its reference, its pass band, the current
result and where that result came from, and then says plainly where the test is
weak — an idealization, a loose band, a single-point check, or a check that is
really *self-consistent* (confirming the code returns its own input).

> **SOIL owns no force law.** SOIL is particle *infrastructure*: storage,
> domains, decomposition, ghost communication, migration, neighbor search,
> integration and output. There is therefore less physics here to validate than
> in DIRT, and every physics-bearing kernel in this ledger (Lennard-Jones,
> gravity, the DSMC collision step) lives **in the example**, not in a SOIL
> crate. What these entries validate is that the substrate carries a correct
> physics kernel to a correct answer — not that SOIL implements the physics.
> The genuine SOIL-owned physics in the ledger is velocity-Verlet integration
> (`soil_verlet`), periodic/ghost geometry and the minimum-image pair set
> (`soil_core`), the octree far-field partition (`soil_core::tree`), and the
> virial stress accumulator (`soil_core::virial`).

**Evidence tiers** (decreasing strength):

| Tier | Meaning | Present in SOIL? |
|---|---|---|
| *Experimental* | a measured laboratory result | **no entry** |
| *Cross-code* | agreement with LAMMPS or another independent solver | **no entry** |
| *Published model / law* | a published closed-form relaxation, scaling or correlation | `dsmc_thermal_relaxation` |
| *Analytical (independent)* | a closed form derived outside the code's own evaluation path | `free_fall`, `lj_dimer`, `orbit_nbody_gravity`, `tree_farfield_proof` |
| *Analytical (self-consistent)* | an exact reference, but one that re-uses the quantity the code was given | `virial_thermo_crossrank`, part of `tree_farfield_proof` |

**The honest headline: SOIL has no cross-code and no experimental validation at
all.** DIRT anchors most of its ledger to LAMMPS and to Kharaz et al. (2001);
SOIL anchors nothing to a second implementation. Its strongest evidence is four
exact closed forms and one exact in-code direct sum. Sibling repositories that
share SOIL's substrate *do* have stronger benchmarks for the same physics —
`dev_soil_dsmc` validates Bird's equilibrium collision rate
`Z = n²σ⟨g⟩/2` to 0.14% and runs Fourier and Couette transport cases,
`grass/examples/verlet_minisolver` gates its own velocity-Verlet
mini-solver on analytic period return and energy conservation, and
`dirt/examples/bench_mpi_decomposition` holds the decomposition-invariance
standard — so the gaps listed at the end of this
document are gaps against work that already exists next door, not against
hypothetical work.

## How the results in this document were obtained

Everything marked **run** was executed on 2026-11-28 on `elizabeth-hpc` from a
clean worktree of commit `3c274b68` through the fleet queue, with exit codes
captured per command (never through a pipe):

```sh
source ~/projects/.build-env
cargo run --release --example free_fall                 # exit 0
cargo run --release --example lj_dimer                  # exit 0
$BENCH_PYTHON examples/orbit_nbody_gravity/sweep.py     # exit 0
$BENCH_PYTHON examples/tree_farfield_proof/sweep.py     # exit 0
$BENCH_PYTHON examples/dsmc_thermal_relaxation/sweep.py # exit 0
$BENCH_PYTHON examples/virial_thermo_crossrank/sweep.py # exit 0
```

Toolchain: `rustc`/`cargo` 1.96.1 (`31fca3adb`, 2026-06-26), Open MPI 5.0.10,
`grass` git `becbc61ec714c1923986815d22b2779a46a9507f` (floating
`branch = "main"`; see [`VERIFICATION.md`](VERIFICATION.md) on why that makes
these numbers only loosely reproducible). Anything marked **committed** was
taken from a checked-in figure, CSV or README and *not* reproduced here; every
such case is flagged.

Every exit code and every number in this document was then **re-run a second
time, independently, on the same day** (queue job `6031`, 44 commands, each exit
code captured by the calling shell and not through a pipe). All six validation
results above reproduced to the last printed digit, and all 44 exit codes
matched. The only quantities that moved between the two runs are the two
*un-gated* wall-clock timings recorded in [`VERIFICATION.md`](VERIFICATION.md)
(`neighbor_hot_path` build times and the `particle_store_facade` receive
measurement), which is the expected behaviour of a single-sample timing on a
shared machine and is why neither is a gate.

---

# Tier 1 — Exact closed-form references for one particle and one pair

## `free_fall` — constant-acceleration kinematics

A single particle is integrated under constant downward acceleration with
`soil_verlet`, next to a second particle with `inv_mass = 0` that must not move.
The reference is the exact kinematic parabola `z = z0 + v0·t + ½·g·t²`, which
velocity Verlet reproduces *exactly* for a constant force.

- **Evidence tier:** analytical (independent), but trivially satisfiable.
- **Reference:** `z(t) = z0 + v0 t + ½ g t²`, `v(t) = v0 + g t`.
- **Pass band:** `|z − z_exact| < 1e-9` and `|vz − vz_exact| < 1e-9` after 1000
  steps of `dt = 1e-3` (`t = 1 s`, `z0 = 10`, `v0 = +5`, `g = −9.81`); the pinned
  atom must stay bit-exactly at `[1, 0, 10]`.
- **Current result (run):** `t = 1: z = 10.095000` against expected
  `10.095000`, `vz = -4.810000`, pinned atom unmoved; `cargo run --release
  --example free_fall` exited **0**.
- **Honest read:** this is the weakest entry in the ledger and should not be read
  as integrator validation. A constant force makes velocity Verlet exact, so the
  test cannot detect a wrong integration *order*, an asymmetric kick/drift split,
  or energy drift — the three things that actually matter about an integrator.
  Over 1000 steps the only error it can accumulate is floating-point round-off,
  and it runs at a single `dt` with no ladder. Its real value is as a smoke test
  of the `soil_verlet` integrator seam and of infinite-mass pinning.

## `lj_dimer` — Lennard-Jones well minimum across a periodic face

Two atoms interact through a 12-6 Lennard-Jones potential (ε = σ = 1, force
cutoff 2.5σ) implemented *in the example*, with the pair straddling a periodic
`x` face so that one partner is a ghost image and the pair energy comes back
through reverse communication on a custom `AtomData` column. The example damps
the pair into force balance and compares the relaxed separation and total
potential energy with the closed-form minimum of the LJ potential.

- **Evidence tier:** analytical (independent) for the equilibrium point;
  substrate-plumbing validation for everything else.
- **Reference:** `r_min = 2^(1/6) σ = 1.122462048`, `U(r_min) = −ε = −1`.
- **Pass band:** `|r − r_min| < 1e-6` and `|U − (−ε)| < 1e-6`; at least one ghost
  must be present at the end, proving the pair really was ghost-mediated.
- **Current result (run):** `r = 1.122462048`, `|r − r_min| = 0.000e0`,
  `U = −1.000000000 ε`, `|U − (−ε)| = 0.000e0`, 2 ghosts present;
  `cargo run --release --example lj_dimer` exited **0**.
- **Honest read:** the reference is a genuine closed form, not the code's own
  output, so this does test the force/energy evaluation at one point — but only
  at the single point where the force vanishes. It says nothing about the shape
  of the potential away from the minimum, nothing about the cutoff treatment, and
  nothing about many-body neighbor bookkeeping. Two further weaknesses are worth
  recording. (1) **The searched neighbor range is `1.0`, not the declared
  `2.5σ` force cutoff.** The run's own startup line says so:
  `Neighbor: ghost_cutoff=1.0000 (pair_cutoff=1.0000 + buffer=0.0000)`. The
  example pushes its two atoms with `cutoff_radius = 2.5` *after* `app.prepare()`,
  and `cached_max_cutoff`/`ghost_cutoff` are computed only in `neighbor_setup`
  (`crates/soil_core/src/neighbor/plugin.rs:145-174`), at a point where no atoms
  exist — so `max_skin` is `0` and both fall back to `bin_size = 1.0`. The
  in-source comment at `plugin.rs:154` that the cutoff “will be updated on first
  neighbor rebuild” does not hold on current `main`: `cached_max_cutoff` is
  assigned in exactly one place (`plugin.rs:173`). Pair *acceptance* does use the
  per-atom radii, `(r_i + r_j)·skin_fraction = 6.5σ`
  (`neighbor/pair_list.rs:135`), but the bin stencil and the ghost halo that
  acceptance ever gets to see are sized from `1.0`. With the dimer at `1.12σ`
  nothing is missed, so the example passes — but it therefore does **not**
  validate that the ghost halo and bin stencil cover the declared force cutoff,
  and the mismatch is a substrate hazard rather than an example detail (followup
  below). (2) There is no cross-code comparison; LAMMPS `pair_style lj/cut`
  on the same dimer would cost almost nothing and is not done.

---

# Tier 2 — Long-range interaction and far-field approximation

## `orbit_nbody_gravity` — two-body Kepler period and energy drift

A Barnes-Hut treecode built on SOIL's `Octree` integrates a two-body circular
orbit with `G = 1`, chosen so the exact period is `2π`. The sweep also runs a
deliberately broken opening angle (`theta = 4.0`, which accepts the root
monopole) as a negative control.

- **Evidence tier:** analytical (independent) + negative control.
- **Reference:** circular two-body Kepler period `T = 2π = 6.283185307180` at
  `G = 1`; exact energy conservation for the closed orbit.
- **Pass band:** period relative error `< 1e-3`; max relative energy drift
  `< 1e-6` at `theta = 0.5` over 4 periods at `dt = T/4000`; negative control
  must drift `> 1e-2`.
- **Current result (run):** period `6.283190474888` (rel err `8.225e-7`), max
  energy drift `1.538e-12`, final drift `1.021e-14`; negative control period rel
  err `8.595e-1` and drift `1.924e2`;
  `$BENCH_PYTHON examples/orbit_nbody_gravity/sweep.py` exited **0**.

![ORBIT N-body gravity validation](orbit_nbody_gravity/plots/orbit_nbody_gravity.png)

*Measured two-body period against the analytic Kepler reference `2π` and the
`1e-3` period gate, with the measured max relative energy drift against the
`1e-6` gate and the `theta = 4.0` negative-control threshold. Committed figure,
regenerated by the run recorded above.*

- **Honest read:** a real analytical check with a real negative control, and the
  energy margin is six orders inside its gate. But it is **one** orbit
  configuration: two equal masses (`m = 0.5` each, `M = 1`, `a = 1`), circular,
  one `theta`, one `dt`. There is no eccentric orbit (where symplectic
  integrators are actually stressed), no `dt` convergence ladder to confirm
  second order, no `theta` → error scaling claim, and no comparison with an
  independent N-body code or with published Barnes-Hut accuracy data. Period and
  energy drift are also two scalars: a sign error in a transverse force
  component that preserved both would pass. Note too that the velocity-Verlet
  kick/drift/kick loop here is written **inside the example**
  (`main.rs:114-141`), so this entry does not validate `soil_verlet`; the only
  SOIL code under test is `soil_core::Octree`.

## `tree_farfield_proof` — octree near/far partition and monopole treecode

Three checks on `soil_core::tree`: that the octree's near set is exactly the
brute-force neighbor set at five cutoffs including all-pairs; that a monopole
treecode reproduces the direct `1/r` sum and converges as the opening angle
shrinks; and that treecode interaction counts grow sub-quadratically.

- **Evidence tier:** analytical (independent) for the partition — the brute-force
  pair set is an exact, differently-computed reference. Analytical
  (self-consistent) for the potential — the direct `O(N²)` sum is exact for the
  `1/r` kernel but is the *same code's* kernel, so a wrong kernel would be
  reproduced by both sides.
- **Reference:** brute-force `O(N²)` neighbor set; direct `O(N²)` sum
  `φ_i = Σ_{j≠i} q_j / r_ij`; direct-sum work `n²/2`.
- **Pass band:** near/far partition exact at every cutoff; max relative error at
  `theta = 0.2` `< 5e-2`; mean-error convergence from `theta = 0.4` to `0.2`
  `≥ 2.5×`; log-log interaction-count growth exponent `< 1.6`.
- **Current result (run):** partition exact at all five cutoffs (`near+far =
  319600` every time); max rel err at `theta = 0.2` = `1.04e-4`; mean-error
  convergence `8.95×`; growth exponent `1.344` (direct sum is `2.0`);
  `$BENCH_PYTHON examples/tree_farfield_proof/sweep.py` exited **0**.
![tree far-field proof](tree_farfield_proof/plots/tree_farfield_proof.png)

*Measured treecode error against the `theta²` reference and the `5e-2`
max-error tolerance, plus measured tree interaction counts against the direct
`n²/2` reference. Committed figure, regenerated by the run recorded above.*

- **Honest read:** the partition half is the strongest check in this repository —
  an exact set equality against an independently computed reference at five
  cutoffs. The potential half is weaker than it looks: it proves the treecode
  converges to *this code's* direct sum, which is the right internal consistency
  statement but not external validation, and it is monopole-only (no quadrupole
  term, no FMM comparison, no published error constant). The convergence gate
  `≥ 2.5×` is also much looser than the `~4×` that `theta²` scaling would imply,
  and the observed `8.95×` is better than `theta²`, which is unexplained rather
  than predicted.

---

# Tier 3 — Kinetic theory

## `dsmc_thermal_relaxation` — BGK exponential anisotropy decay

A homogeneous Maxwell-molecule DSMC gas is started with anisotropic temperatures
and relaxed toward isotropy. SOIL supplies particle state and cell binning; the
collision step and the comparison live in the example. The reference is the BGK
relaxation model: the temperature anisotropy decays as `exp(−τ)` in units of the
mean collision time.

- **Evidence tier:** published model / law (Bhatnagar, Gross & Krook 1954).
- **Reference:** `A(τ)/A₀ = exp(−τ)`; fitted decay rate 1.0.
- **Pass band:** final anisotropy ratio within **±20%** of `exp(−τ)`; fitted
  decay rate `1.0 ± 0.08`.
- **Current result (run):** 32768 particles in 32 SOIL bins, 65536 accepted
  collisions, `τ = 2.0`; final `Tx = 1.125897`, `Ty = 0.941169`,
  `Tz = 0.932271`; measured `A/A₀ = 0.125558` against BGK `0.135335`, relative
  error `7.224e-2`; fitted rate `1.015822`;
  `$BENCH_PYTHON examples/dsmc_thermal_relaxation/sweep.py` exited **0**.
![DSMC thermal relaxation](dsmc_thermal_relaxation/plots/dsmc_thermal_relaxation.png)

*Measured thermal-anisotropy decay against the BGK `exp(−τ)` reference, with the
±20% final-ratio pass band and the `1.0 ± 0.08` fitted-rate gate. Committed
figure, regenerated by the run recorded above.*

- **Honest read:** PASS, but with the loosest band in the ledger. A ±20% band on
  a decay ratio admits a great deal of wrong physics; the measured 7.2% error
  consumes a third of it and is not explained (it is consistent with the known
  BGK-vs-Maxwell-molecule difference in the relaxation *rate* of the second
  moment, but the example does not say so or use the exact Maxwell-molecule
  rate). The fitted-rate gate is partly self-consistent, because `τ` is
  normalized by the collision time the example itself computes from its own
  collision frequency. There is one seed and no ensemble, so no statistical
  error bar; the committed figure is a single realization. Finally, the whole
  check is single-cell-homogeneous: no transport coefficient, no gradient, no
  wall. The sibling `dev_soil_dsmc` repository validates the same collision step
  far more sharply — Bird's collision rate to 0.14% with 1% gates on 1, 2 and 4
  ranks, plus Fourier heat flow and Couette flow — and this example does not
  reference or reuse any of it.

---

# Tier 4 — Derived continuum quantities (self-consistent)

## `virial_thermo_crossrank` — virial stress through the MPI reduction

Two pair contributions are declared in TOML; `soil_core::virial` accumulates
them and `soil_print` reduces the six `virial_*` thermo columns globally. The
same case runs on 1, 2 and 4 ranks, with the declared contributions split across
ranks on the multi-rank layouts.

- **Evidence tier:** analytical (self-consistent). The reference is the direct
  sum `Σ r_ij ⊗ F_i` over the same rows the code is handed, so it confirms the
  accumulator and the reduction, not any stress physics.
- **Reference:** committed analytic tensor
  (`data/reference.csv`: `xx = −2.0`, `yy = −3.0`, `zz = 12.5`, `xy = −19.0`,
  `xz = 28.0`, `yz = 1.0`).
- **Pass band:** `max |thermo − analytic| ≤ 1e-12` on every rank count, and
  `max |n_k − n_1| ≤ 1e-12` cross-rank.
- **Current result (run):** `0.000e+00` on n1, n2 and n4, and `0.000e+00`
  cross-rank; `$BENCH_PYTHON examples/virial_thermo_crossrank/sweep.py` exited
  **0**. (This is the only MPI validation example in the repository that still
  compiles — see [`VERIFICATION.md`](VERIFICATION.md).)
![virial thermo cross-rank validation](virial_thermo_crossrank/plots/virial_thermo_crossrank.png)

*Measured `virial_xx..virial_yz` thermo columns on 1, 2 and 4 MPI ranks against
the committed analytic tensor and the `1e-12` tolerance. Committed figure,
regenerated by the run recorded above.*

- **Honest read:** exact, and genuinely useful as an MPI-reduction and
  thermo-wiring gate, but it is not scientific validation of stress. A real
  validation would compute the virial pressure of a Lennard-Jones fluid at a
  published state point and compare with the NIST SRSW / Johnson et al. (1993)
  LJ equation of state, or with LAMMPS `compute pressure` on the same
  configuration. Nothing like that exists in SOIL. It is listed here rather than
  in `VERIFICATION.md` only because the quantity is physical; the evidence is
  verification-grade.

---

## Summary table

| Example | Reference | Tier | Pass band | Result (provenance) | Main gap |
|---|---|---|---|---|---|
| `free_fall` | exact constant-`a` parabola | analytical (independent, trivially exact) | `1e-9` after 1000 steps of `dt = 1e-3` | PASS, exact match (run, exit 0) | constant force makes VV exact; no `dt` ladder, no energy content |
| `lj_dimer` | `r_min = 2^(1/6)σ`, `U = −ε` | analytical (independent) | `1e-6` on both | PASS, `0.000e0` on both (run, exit 0) | one point of a potential; searched neighbor/ghost range is `1.0` under a declared `2.5σ` force cutoff; no LAMMPS comparison |
| `orbit_nbody_gravity` | Kepler `T = 2π`, energy conservation | analytical (independent) + negative control | period `<1e-3`, drift `<1e-6`, control `>1e-2` | PASS, `8.225e-7` / `1.538e-12` / `1.924e2` (run, exit 0) | one circular orbit, one `theta`, one `dt`; no eccentricity, no order study, no second code; integrator is the example's own, not `soil_verlet` |
| `tree_farfield_proof` | brute-force pair set; direct `1/r` sum; `n²/2` | analytical (independent) for partition, self-consistent for potential | exact partition; `<5e-2` max err; `≥2.5×` convergence; exponent `<1.6` | PASS, exact / `1.04e-4` / `8.95×` / `1.344` (run, exit 0) | monopole only; the potential reference is the same code's kernel; convergence gate looser than `theta²` |
| `dsmc_thermal_relaxation` | BGK `exp(−τ)` (Bhatnagar-Gross-Krook 1954) | published model | ratio ±20%, rate `1.0 ± 0.08` | PASS, `7.224e-2` err, rate `1.015822` (run, exit 0) | ±20% is very loose; single seed, no error bar; `τ` self-normalized; sibling `dev_soil_dsmc` is far sharper |
| `virial_thermo_crossrank` | `Σ r_ij ⊗ F_i` over declared rows | analytical (self-consistent) | `1e-12` vs analytic and cross-rank | PASS, `0.000e+00` everywhere (run, exit 0) | measures its own input; no LJ-fluid pressure or EOS comparison |

## What is not validated

- **No cross-code comparison exists anywhere in SOIL.** Not one entry is checked
  against LAMMPS or any other independent solver, even where it would be cheap
  (`lj_dimer`, virial pressure, `fix deform`).
- **No experimental reference exists anywhere in SOIL.** Every entry is
  analytical, a published model, or self-consistent.
- **The integrator is not actually validated.** `free_fall` is exact by
  construction and `orbit_nbody_gravity` fixes a single `dt`. There is no
  second-order convergence demonstration and no long-time symplectic
  energy-drift study for `soil_verlet`.
- **Periodic and triclinic geometry are not validated against a physical
  reference.** The minimum-image pair set and the triclinic tilt factors are
  covered by unit tests and by `lj_dimer`'s two-atom ghost pair only; no lattice
  sum, no cohesive energy, no sheared-box energy invariance.
- **`soil_deform` has no scientific validation and no example at all** — box
  deformation (`erate`/`vel`/`final`) and Lees-Edwards `xy` shear are covered
  only by 28 in-crate unit tests. This is the single largest unvalidated physics
  surface in the repository.
- **`soil_fixes` (`[[pin]]`) is checked by one assertion** in `free_fall`
  (`inv_mass = 0` does not move) plus 6 unit tests.
- **Thermo quantities other than the virial** — temperature, kinetic energy,
  pressure in `soil_print` — have no analytical or cross-code check; no
  equipartition test exists.
- **Four of the five MPI validation examples do not compile on `main`**, so the
  parallel claims in the previous version of this index are currently
  unsupported by any executable. That is a verification defect and is itself
  documented in [`VERIFICATION.md`](VERIFICATION.md).

---

# Missing validation

Ranked by how much physics SOIL implements that no independent reference
currently checks, highest first. Each is emitted as a `FOLLOWUP` line so the
planner can turn it into a benchmark goal. None of these can be closed by
widening a band; each needs a new reference.

**1. Velocity-Verlet order and symplectic energy behaviour (`soil_verlet`).**
SOIL owns this integrator and `soil_verlet` is consumed directly by five
repositories (`dirt`, `dev_soil_sph`, `dev_soil_peri`, `dev_soil_dsmc`,
`dev_couple_dem_cfd`), yet the only checks are a constant-force one-step
exactness test and a single-`dt` orbit. A `dt` ladder against the analytic
harmonic oscillator would demonstrate the expected global second order and
bounded energy oscillation; `grass/examples/verlet_minisolver` already has the
analytic period-return and energy-conservation pattern to copy, for a different
integrator.

    FOLLOWUP: goal=soil-bench-verlet-order repo=soil track=sim-gap title="examples/bench_verlet_order: dt-ladder validation of soil_verlet against the analytic harmonic oscillator — demonstrate global second order (fitted slope 2.0 +/- 0.1), bounded long-time energy oscillation at 1e4 periods, and exact reversibility on time reversal; cross-check one point against grass/examples/verlet_minisolver"

**2. Box deformation and Lees-Edwards shear (`soil_deform`).** An explicit
LAMMPS `fix deform` analogue with four styles and affine remapping, with zero
examples and zero scientific validation. Independent references are available:
affine remapping must leave a thermalized ideal gas's reduced coordinates
invariant, Lees-Edwards must produce a linear streaming profile with the correct
image-velocity offset, and LAMMPS `fix deform` can run the identical box history.

    FOLLOWUP: goal=soil-bench-deform-lebc repo=soil track=sim-gap title="examples/bench_deform_lebc: validate soil_deform erate/vel/final affine remapping and Lees-Edwards xy shear against LAMMPS fix deform on an identical box history and against the analytic linear streaming profile; gate remapped reduced coordinates to 1e-12 and the measured shear-rate profile slope to 1% of erate"

**3. Virial pressure against a published equation of state.** The virial
accumulator is validated only against its own input. A Lennard-Jones fluid at a
published state point gives a real external reference.

    FOLLOWUP: goal=soil-bench-lj-virial-eos repo=soil track=sim-gap title="examples/bench_lj_virial_eos: compute LJ-fluid pressure and energy from soil_core::virial and soil_print thermo at NIST SRSW state points (T*=0.85/1.00/2.00, rho*=0.005..0.9) and gate against the published NIST values and Johnson et al. (1993) LJ EOS; include a LAMMPS compute-pressure cross-check on the identical configuration"

**4. Periodic and triclinic geometry against a lattice sum.** The minimum-image
convention, ghost halo and triclinic tilt are the substrate's core geometric
physics and are only unit-tested. The LJ fcc lattice cohesive energy
from the standard `A6`/`A12` lattice sums (textbook value, about `−8.6 ε` per
atom; the benchmark must re-derive it from the published sums rather than trust
this figure) is an exact external reference, and a sheared triclinic box must
leave it unchanged.

    FOLLOWUP: goal=soil-bench-lattice-sum repo=soil track=sim-gap title="examples/bench_lattice_sum: validate SOIL periodic/minimum-image geometry and triclinic tilt by summing the LJ 12-6 energy of an fcc lattice against the cohesive energy re-derived from the published A6/A12 fcc lattice sums, with a cutoff-convergence ladder, and require the same energy to 1e-12 under a Lees-Edwards sheared triclinic box"

**5. DSMC relaxation against the exact Maxwell-molecule rate and an ensemble.**
The present ±20% BGK band is the loosest gate in the ledger and the 7.2% residual
is unexplained. The exact Maxwell-molecule second-moment relaxation rate is
known analytically, and `dev_soil_dsmc` already validates Bird's collision rate
to 0.14%.

    FOLLOWUP: goal=soil-bench-dsmc-maxwell-rate repo=soil track=sim-gap title="examples/dsmc_thermal_relaxation hardening: replace the +/-20% BGK ratio band with the exact Maxwell-molecule second-moment relaxation rate, add a seeded ensemble (>=16 seeds) with a block-averaged error bar, and cross-check the equilibrium collision rate Z = n^2 sigma <g> / 2 against dev_soil_dsmc's 1% gate; record a FAIL honestly if the tightened band is missed"

**6. Thermo temperature and kinetic energy against equipartition.** `soil_print`
reports temperature and kinetic energy with no analytical check at all.

    FOLLOWUP: goal=soil-bench-equipartition repo=soil track=sim-gap title="examples/bench_equipartition: validate soil_print thermo temperature and kinetic energy for an NVE ideal gas against Maxwell-Boltzmann equipartition with the correct degrees-of-freedom convention, gate the measured T to 3 sigma of the analytic sampling error over a seeded ensemble, and verify the result is identical on 1, 2 and 4 MPI ranks"

**7. Far-field accuracy against an independent long-range method.** The treecode
is validated against its own direct sum. An independently implemented reference
(Ewald sum for a periodic charge lattice, or a published Barnes-Hut error curve)
would make the far-field claim external rather than internal.

    FOLLOWUP: goal=soil-bench-farfield-external repo=soil track=sim-gap title="examples/bench_farfield_external: validate the soil_core::tree monopole treecode against an independently implemented reference (Ewald sum for a periodic point-charge lattice, or dev_couple_matrix's direct potential) and against the published theta^2 Barnes-Hut error scaling, replacing the current 2.5x self-convergence gate with a fitted exponent gate"

**8. Lennard-Jones forces against LAMMPS across the whole curve.** `lj_dimer`
checks the single point where the force vanishes. A swept-separation force/energy
comparison against LAMMPS `pair_style lj/cut` would validate the curve and the
cutoff treatment, and would have to cross the `1.0` searched range that the
present example never leaves (item 9).

    FOLLOWUP: goal=soil-bench-lj-curve-lammps repo=soil track=sim-gap title="examples/bench_lj_curve: sweep the lj_dimer separation from 0.9 to 2.6 sigma and compare SOIL force and energy with LAMMPS pair_style lj/cut at 1e-12 relative error, including the cutoff discontinuity; assert at every separation that the realized ghost_cutoff and bin stencil cover the declared 2.5 sigma force cutoff, which the current single-point example does not reach"

**9. The searched neighbor range can silently be smaller than the force
cutoff.** This is a *finding*, not just a missing benchmark, and it is reported
rather than fixed because it lives in substrate code
(`crates/soil_core/src/neighbor/plugin.rs`). `cached_max_cutoff` and
`ghost_cutoff` are derived from the per-atom `cutoff_radius` column exactly once,
in `neighbor_setup` at `PostSetup` (`plugin.rs:145-174`); the only assignment to
`cached_max_cutoff` in the crate is `plugin.rs:173`. Any run that creates its
particles after that point — `lj_dimer` calls `app.prepare()` at `main.rs:197`
and pushes its atoms at `:210`, which is the natural way to assemble a case by
hand — keeps `max_skin = 0`, so both quantities fall back to `bin_size` (`1.0`
by default) while pair acceptance goes on comparing against
`(r_i + r_j)·skin_fraction`. Examples that insert their particles from inside a
setup system instead (`neighbor_hot_path` does, at `main.rs:68`) get the
intended cutoff: its polydisperse case reports `pair_cutoff=1.1799`, consistent
with its largest radius. The in-source comment at `plugin.rs:154` says the
cutoff "will be updated on first neighbor rebuild", and on current `main` it is
not. The consequence is silent missed interactions, not an error: the ghost halo
is too thin and the bin stencil too short, with nothing reporting a mismatch.
`lj_dimer` passes only because its dimer sits at `1.12σ`.

    FOLLOWUP: goal=soil-neighbor-cutoff-after-setup repo=soil track=sim-gap title="FINDING (substrate, soil_core::neighbor): cached_max_cutoff and ghost_cutoff are computed only in neighbor_setup at PostSetup (plugin.rs:145-174, sole assignment at :173), so any case whose particles are created after prepare() silently searches bin_size=1.0 while pair acceptance uses (r_i+r_j)*skin_fraction -- lj_dimer declares a 2.5 sigma LJ cutoff and runs with ghost_cutoff=1.0. Either recompute the cutoff on neighbor rebuild as the plugin.rs:154 comment already promises, or hard-error when max cutoff_radius exceeds the realized ghost_cutoff; add a gate that constructs atoms post-prepare and requires the realized ghost halo to cover the largest cutoff_radius"
