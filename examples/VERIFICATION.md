# SOIL Numerical and Software Verification

This document records evidence that SOIL is numerically stable, reproducible,
parallel-correct, and wired through its public APIs as intended. These checks are
important release gates, but they are **not** independent evidence that SOIL's
physics-bearing pieces reproduce an experiment, a theory, or another solver.

Scientific validation lives in [`VALIDATION.md`](VALIDATION.md).

Each entry gives its evidence tier, its reference, its pass band, the current
result and where that result came from, and an honest statement of where the
check is weak. Four gates are currently **BROKEN** — their executables no longer
compile — and that is recorded here rather than quietly dropped, because a gate
that cannot run is not a passing gate.

## How the results in this document were obtained

Everything marked **run** was executed on 2026-11-28 on `elizabeth-hpc` from a
clean worktree of commit `3c274b68`, through the fleet queue, with the exit code
of each command captured directly (never through a pipe, which would report the
exit status of the last pipeline stage instead):

```sh
source ~/projects/.build-env
cargo test --workspace --lib --tests                        # exit 0
cargo test --release --workspace --lib --tests              # exit 101  (1 failure)
cargo test --release --workspace --lib --tests --no-fail-fast   # exit 101, all crates run
cargo build --release --examples                            # exit 101  (4 examples)
cargo build --release --example <name>                      # per example, see table
$BENCH_PYTHON examples/<name>/sweep.py                      # per sweep, see table
cargo build --no-default-features --features precision-single -p soil_core -p soil_print -p soil_verlet   # exit 0
cargo build --no-default-features --features precision-mixed  -p soil_core -p soil_print -p soil_verlet   # exit 0
cargo build --no-default-features --features precision-single --examples                                  # exit 101
cargo build --no-default-features --features precision-mixed  --examples                                  # exit 101
cargo test  --no-default-features --features precision-single -p soil_core --lib                          # exit 101
cargo test  --no-default-features --features precision-mixed  -p soil_core --lib                          # exit 101
cargo doc --no-deps --workspace --no-default-features --features precision-double                         # exit 0
```

Toolchain: `rustc`/`cargo` 1.96.1 (`31fca3adb`, 2026-06-26), Open MPI 5.0.10,
`grass` git `becbc61ec714c1923986815d22b2779a46a9507f`. Anything marked
**committed** was read from a checked-in figure, CSV or README and was *not*
reproduced, because its executable no longer builds.

The whole command set was then **run a second time, independently, on the same
day** (queue job `6031`: 44 commands, each exit code captured by the calling
shell rather than through a pipe). All 44 exit codes and every printed gate
number reproduced exactly. Two un-gated wall-clock numbers moved, as a
single-sample timing on a shared box should: the `neighbor_hot_path` scalar/SIMD
build times and the `particle_store_facade` receive measurement. Both are
recorded below with both runs' values, precisely so that nobody mistakes them
for gates.

**Scope of this inventory.** Everything this repository can gate is listed in
one of these two documents: 17 example directories (16 registered `[[example]]`
entries plus `particleswith_queries`, which drives `cargo test` instead of a
`main.rs`), 17 per-example `README.md` files, 13 `sweep.py` drivers, 204 tests
across six crates (203 lib tests plus
`crates/soil_core/tests/query_hot_loop.rs`), the three `precision-*` feature
modes, and the documentation build. SOIL has **no** `validation/` directory and
**no** `validation/manifest.toml`: unlike `dirt`, whose
`examples/ci_validation.py` enumerates its benches, SOIL has no
machine-readable manifest of its own gates. That is part of why four of them
could stop compiling unnoticed.

## Status at a glance

| Gate | Kind | Band | Result | Provenance |
|---|---|---|---|---|
| `cargo test --workspace --lib --tests` (debug) | test suite | all pass | **PASS** 203 lib + 1 integration test, exit 0 | run |
| `cargo test --release --workspace --lib --tests` | test suite | all pass | **FAIL** 1 of 148 `soil_core` tests, exit 101 | run |
| `atomdata_row_contract` | row-count contract | exact | **PASS**, exit 0 | run |
| `particle_store_facade` | framed migration + rollback | exact | **PASS**, exit 0 | run |
| `particleswith_queries` | typed query + zero-alloc | 5 cases, 0 allocations | **PASS**, exit 0 | run |
| `typed_system_labels` | schedule accept/reject matrix | 4/4 | **PASS** 4/4, exit 0 | run |
| `neighbor_hot_path` | SIMD vs scalar pair parity | exact set equality | **PASS**, exit 0 | run |
| `virial_thermo_crossrank` | MPI reduction on 1/2/4 ranks | `1e-12` | **PASS** `0.000e+00`, exit 0 | run |
| `overlap_forward_validate` | MPI overlap vs baseline | `1e-12` | **BROKEN**, does not compile, sweep exit 1 | run |
| `exchange_multihop_gate` | MPI multi-hop hard error | nonzero exit + message | **BROKEN**, does not compile, sweep exit 1 | run |
| `polydisperse_neighbor_rebuild` | MPI neighbor vs brute force | 0 missing, 0 extra | **BROKEN**, does not compile, sweep exit 1 | run |
| `neighbor_comm_profile` | perf/alloc/comm counters | phases present | **BROKEN**, does not compile, sweep exit 101 | run |
| `precision-single` / `precision-mixed` libraries | build | compiles | **PASS**, exit 0 | run |
| `precision-single` / `precision-mixed` examples | build | compiles | **FAIL**, exit 101 | run |
| `precision-single` / `precision-mixed` `soil_core` tests | test suite | all pass | **FAIL** 1 of 148, exit 101 | run |
| `cargo doc --no-deps --workspace` | docs build | no error | **PASS**, exit 0 | run |
| CI | any automated gate | — | **none exists** since `66271bf` (2026-07-19) | repository state |

---

## Numerical verification

### Far-field convergence and work scaling

[`tree_farfield_proof`](tree_farfield_proof/) is the only convergence study in
the repository. It shrinks the octree opening angle and requires the mean
relative error against the direct `1/r` sum to fall, and it fits the growth
exponent of the treecode interaction count.

- **Reference:** the code's own direct `O(N²)` sum (exact for the kernel);
  direct-sum work `n²/2`.
- **Pass band:** mean-error convergence `theta = 0.4 → 0.2` of at least `2.5×`;
  log-log interaction-count growth exponent `< 1.6`.
- **Current result (run):** convergence `8.95×`; exponent `1.344`; exit **0**.
- **Honest read:** this is self-convergence toward the same code's exact sum, not
  convergence toward an external reference, and the `2.5×` gate is looser than
  the `~4×` that `theta²` scaling implies — so an implementation converging at
  the wrong *rate* could still pass. The scaling exponent is a work count, not an
  accuracy statement.

### Energy drift under the octree gravity integrator

[`orbit_nbody_gravity`](orbit_nbody_gravity/) gates max relative energy drift at
`1e-6` with a `theta = 4.0` negative control required to exceed `1e-2`.

- **Current result (run):** max drift `1.538e-12`, control `1.924e2`; exit **0**.
- **Honest read:** a genuine stability check with a working negative control, but
  at a single `dt` (`T/4000`, 4 periods) and a single circular orbit. It is not a
  convergence study, and the kick/drift/kick loop is written inside the example
  (`orbit_nbody_gravity/main.rs:114-141`), so it is not evidence about
  `soil_verlet`.

### There is no timestep, particle-count, or box-size convergence ladder

DIRT's `bench_convergence` re-runs its
problems over resolution ladders and checks convergence toward the finest
timestep, largest particle count and largest box. **SOIL has no equivalent.**
`soil_verlet` is consumed directly by five repositories without a demonstrated
convergence order, and no example varies the particle count or box size to check
finite-size behaviour. This is the largest hole in SOIL's numerical
verification; see the followups at the end.

---

## Reproducibility and restart verification

### Restart round-trip is bit-identical, in-process and serial only

`soil_print`'s restart path is covered by in-crate tests
(`crates/soil_print/src/tests.rs`): `substrate_restart_roundtrip_bincode_bit_identical`,
`substrate_restart_roundtrip_json_bit_identical`,
`production_read_restart_constructs_complete_zero_image_rows` and
`substrate_restart_and_migration_roundtrip`.

- **Evidence tier:** exact bit comparison (unit test).
- **Pass band:** every restart field bit-identical after a write/read round trip,
  in both the bincode and JSON formats.
- **Current result (run):** part of the 203 passing debug tests; `cargo test
  --workspace --lib --tests` exited **0**.
- **Honest read:** weak in three ways that matter. It is a single-process,
  in-memory round trip — it never writes a file from one process and reads it in
  another, never crosses an MPI rank count (writing on 4 ranks and restarting on
  2 is the case most likely to break), and it is not a *trajectory* comparison:
  nothing checks that a checkpoint-and-resume run reproduces an uninterrupted
  run, which is what DIRT's
  `bench_restart_determinism` does.

### There is no determinism gate

Nothing in SOIL byte-compares two same-seed runs, and nothing checks that a
changed seed produces a different state. The seeded layouts in
`polydisperse_neighbor_rebuild` and `neighbor_hot_path` are deterministic by
construction but their reproducibility is never asserted.

### Results are only loosely reproducible: the dependency is floating

`Cargo.lock` is in `.gitignore`, and all five `grass_*` dependencies are declared
as `git = "…", branch = "main"`. A checkout of this commit therefore resolves
whatever `grass/main` points at on the day it is built; the numbers in these two
documents were produced against `grass`
`becbc61ec714c1923986815d22b2779a46a9507f` (confirmed from the `Cargo.lock` the
build generated locally; the file itself is not committed). Nothing in the
repository records that revision, so a future reader cannot reproduce these
numbers exactly, and a `grass` change can turn a gate red without any commit to
SOIL.

### Committed reference data sits in a gitignored path

`.gitignore:10` excludes `**/data/` and `.gitignore:11` excludes `*.csv`, yet
two CSVs are tracked inside it:
`examples/virial_thermo_crossrank/data/reference.csv` — the *analytic reference
tensor* for the one MPI validation that still runs — and
`examples/neighbor_comm_profile/data/profile_summary.csv`. Both exist only
because they were force-added; `git check-ignore --no-index` confirms the
pattern matches them. Every other `data/*.csv` a sweep writes
(`atomdata_row_contract`, `particle_store_facade`, `particleswith_queries`,
`neighbor_hot_path`) is untracked and invisible to `git status`.

- **Honest read:** the exposure is narrower than it first looks, and the limit
  was checked rather than assumed: for a path already in the index, tracking
  wins — appending a line to `reference.csv` does appear as ` M` in
  `git status`, and `git clean` never removes tracked files. What remains is a
  real trap for *new* data: any reference input a future benchmark adds under a
  `data/` directory needs `git add -f`, so a goal can commit its driver and its
  plot while silently omitting the reference it is gated against, with nothing
  in `git status` to warn it. It is also why every sweep-generated CSV in this
  repository is invisible to review, while `plots/*.png` are tracked normally
  and the `neighbor_hot_path` plot *does* show as dirty after a run.

---

## MPI and parallel correctness

### Virial reduction across ranks — the one MPI gate that still runs

[`virial_thermo_crossrank`](virial_thermo_crossrank/) runs the same declared
pair contributions on 1, 2 and 4 ranks and compares the six reduced `virial_*`
thermo columns with the committed analytic tensor.

- **Reference:** `data/reference.csv`, the direct sum over the declared rows.
- **Pass band:** `max |thermo − analytic| ≤ 1e-12` per rank count, and
  `max |n_k − n_1| ≤ 1e-12` cross-rank.
- **Current result (run):** `0.000e+00` on n1, n2, n4 and cross-rank;
  `$BENCH_PYTHON examples/virial_thermo_crossrank/sweep.py` exited **0**.
- **Honest read:** this establishes that the reduction and the thermo wiring are
  rank-invariant for *declared, static* contributions. It does not move a single
  particle, so it exercises neither migration, nor border construction, nor the
  neighbor list under decomposition.

![virial thermo cross-rank validation](virial_thermo_crossrank/plots/virial_thermo_crossrank.png)

### BROKEN — overlapped forward communication

[`overlap_forward_validate`](overlap_forward_validate/) is supposed to prove
`soil_core::forward_comm_overlap` matches the non-overlapped path to the FP floor
on 1, 2 and 4 ranks, and to measure the opt-in `forward_precision = "f32"`
drift.

- **Pass band (unchanged):** `max |overlap − baseline| ≤ 1e-12` on every layout;
  interior and boundary work both non-empty.
- **Last recorded result (committed README and figure):** matched baseline to the
  tolerance on all layouts; f32-forward drift `4.733e-05` on 2 ranks and
  `5.778e-05` on 4 ranks.
- **Current result (run):** **BROKEN.** `cargo build --release --example
  overlap_forward_validate` exits **101** with 4 errors —
  `E0618: expected function, found usize` at `main.rs:226` and `:238`
  (`for i in 0..nlocal()` where `nlocal` is a local binding) and
  `E0070: invalid left-hand side of assignment` at `:302` and `:332`
  (`atoms.natoms() = …`, `atoms.nlocal() = …`). The sweep exits **1** with
  `build failed`.
- **Honest read:** the committed numbers predate the particle-store lockdown
  (merge `8324274`, 2026-07-14), which replaced the public `nlocal`/`natoms`
  fields with accessor methods. That merge updated 12 example files but left this
  one — and three others — uncompilable. **The MPI claims in the previous version
  of the validation index are therefore not currently backed by anything
  executable.** This was also the one example the deleted CI workflow ran as its
  MPI gate.

![overlap forward validation](overlap_forward_validate/plots/overlap_forward_validate.png)

*Committed figure: measured max state difference between overlap and baseline
against the `1e-12` tolerance, plus the interior/boundary work split. Stale — the
executable that produced it no longer compiles.*

![f32 forward drift](overlap_forward_validate/plots/f32_forward_drift.png)

*Committed figure: opt-in f32-forward final-state drift against an f32 ulp-scale
reporting floor. Stale, same reason.*

### BROKEN — multi-hop exchange hard-error gate

[`exchange_multihop_gate`](exchange_multihop_gate/) requires that an atom needing
more than one neighbor hop during exchange stops the run with an actionable error
rather than being mis-binned.

- **Pass band (unchanged):** 4-rank release run exits nonzero *and* reports
  `SOIL exchange left`.
- **Last recorded result (committed README and figure):** PASS.
- **Current result (run):** **BROKEN.** `cargo build --release --example
  exchange_multihop_gate` exits **101**:
  `E0133: call to unsafe function Atom::push_test_atom is unsafe and requires
  unsafe function or block` at `main.rs:44`. The sweep exits **1**.
- **Honest read:** the lockdown deliberately made raw structural insertion
  `unsafe`; this example was given a partial update (3 lines in merge `8324274`)
  that did not wrap the call. The *substrate* behaviour being gated — a hard stop
  instead of silent mis-binning — is a safety property, so losing its executable
  is worse than losing a performance number.

![exchange multihop gate](exchange_multihop_gate/plots/exchange_multihop_gate.png)

*Committed figure: the pass/fail gate result. Stale — the executable no longer
compiles.*

### BROKEN — polydisperse neighbor list against brute force on 1/2/4 ranks

[`polydisperse_neighbor_rebuild`](polydisperse_neighbor_rebuild/) compares the
mixed-radius neighbor pair set with an independent brute-force `O(N²)` reference
under MPI decomposition.

- **Pass band (unchanged):** zero missing pairs and zero extra pairs on every
  rank count.
- **Last recorded result (committed README and figure):** PASS on 1, 2 and 4
  ranks.
- **Current result (run):** **BROKEN.** `cargo build --release --example
  polydisperse_neighbor_rebuild` exits **101** with two
  `E0070: invalid left-hand side of assignment` errors at `main.rs:92` and `:99`.
  The sweep exits **1**.
- **Honest read:** this is the most valuable of the four broken gates, because the
  brute-force pair set is a genuinely independent reference and the polydisperse
  per-atom rebuild budget is easy to get subtly wrong. Its loss means SOIL
  currently has *no* executable check that the neighbor list is complete under
  decomposition.

![polydisperse neighbor rebuild](polydisperse_neighbor_rebuild/plots/polydisperse_neighbor_rebuild.png)

*Committed figure: missing and extra pairs against the brute-force mixed-radius
reference on 1, 2 and 4 ranks. Stale — the executable no longer compiles.*

### There is no full-trajectory decomposition-invariance gate

Even with all four examples repaired, SOIL would still lack DIRT's
`bench_mpi_decomposition`: identical runs at `1x1x1`, `2x1x1` and `2x2x1` compared on particle identity and
count, momentum, energy, positions and velocities. `virial_thermo_crossrank`
compares six scalars from a static configuration; `overlap_forward_validate`
compares one path against another at the same rank count. Neither is
decomposition invariance of a moving system.

---

## API and integration contracts

### Row-count contract for `AtomData` registration

[`atomdata_row_contract`](atomdata_row_contract/) registers an empty derived
two-column store after three atoms (default backfill must produce three rows in
both columns), then attempts to register a manual store whose hidden vector
column holds only two rows (registration must reject it).

- **Pass band:** accepted store observes exactly `atom_count = 3`; malformed
  store rejected before communication can index its short column.
- **Current result (run):** `case=late_derived expected=3 observed=3
  accepted=true`, `case=manual_multi_mismatch expected=3 observed=2
  accepted=false`; exit **0**.
- **Honest read:** exact and well-aimed at the invariant that matters, but it
  covers two cases. It does not test a desynchronization appearing *after*
  registration — see the release-mode failure below, which is exactly that case.

![AtomData row contract](atomdata_row_contract/plots/atomdata_row_contract.png)

### `ParticleStore` framed migration and all-or-nothing rollback

[`particle_store_facade`](particle_store_facade/) builds generic SoA particles
through transactional insertion, packs a variable-width multi-record migrant
stream, receives it through the framed batch API, and then requires a valid
stream with a trailing field to fail as one batch and restore the original rows.

- **Pass band:** exact row and order preservation for the multi-record case; no
  partial mutation after the malformed batch; the measured receive workload
  completes.
- **Current result (run):** `framed_multi_record_parity expected=64 observed=64`,
  `trailing_payload_rollback expected=64 observed=64`,
  `facade_comm_measurement expected=2560 observed=2560 elapsed_ns=50184`;
  exit **0**. The re-run reproduced all three counts exactly, with
  `elapsed_ns=49843`.
- **Honest read:** a real transactional-boundary test. The timing row is a
  single-sample measurement with no band, so it is a record, not a gate — the
  0.7% difference between the two runs above is what that record is worth.

![ParticleStore facade validation](particle_store_facade/plots/particle_store_facade.png)

### `ParticlesWith` typed queries and the zero-allocation hot loop

[`particleswith_queries`](particleswith_queries/) is the one example directory
with no `main.rs` and no `[[example]]` entry: its driver runs
`cargo test -p soil_core` for five query tests plus the
`crates/soil_core/tests/query_hot_loop.rs` allocator guard, and compares the
counts with the declared gates in its `config.toml`.

- **Pass band:** `expected_query_cases = 5` and
  `expected_hot_loop_allocations = 0`.
- **Current result (run):** 5 query tests pass, 1 hot-loop test passes, observed
  allocations 0; exit **0**.
- **Honest read:** the zero-allocation guard is a genuinely useful
  GPU-friendliness property — it is what keeps the hot loop a column walk rather
  than a per-particle map. The weaknesses are structural. The driver is a wrapper
  around `cargo test` filtered to `query::tests::`, so it reports nothing the
  test suite would not already catch; it asserts an exact count of 5 passing
  tests, which couples the gate to test *names* rather than to behaviour; and the
  "observed" allocation count it writes to `data/particleswith_queries.csv` and
  plots is the literal constant `0` hardcoded in `sweep.py:78`, not a measured
  value — the real measurement lives inside the Rust test
  (`crates/soil_core/tests/query_hot_loop.rs`). The figure therefore cannot
  display a nonzero allocation count even if one occurred; the gate would fail
  through the test's own exit code instead.

![ParticlesWith acceptance checks](particleswith_queries/plots/particleswith_queries.png)

### Typed scheduler-label seams

[`typed_system_labels`](typed_system_labels/) checks the declared accept/reject
contracts for the required `PBC` provider and the `SORT_ATOMS -> BORDERS` seam.

- **Pass band:** all four declared cases must match (missing provider rejected,
  present provider accepted, for both seams).
- **Current result (run):** `4/4` — `pbc-required-missing reject`,
  `pbc-required-present accept`, `borders-sort-required-missing reject`,
  `borders-sort-required-present accept`; exit **0**.
- **Honest read:** exact contract coverage for two seams out of the 14 phases in
  `ParticleSimScheduleSet`. The other phase orderings have no equivalent gate.

![typed scheduler-label compatibility matrix](typed_system_labels/plots/typed_system_labels_matrix.png)

### SIMD vs scalar neighbor-distance parity

[`neighbor_hot_path`](neighbor_hot_path/) runs the scalar and SIMD-requested
neighbor builders on the same committed uniform and polydisperse layouts and
fails on any pair-set difference.

- **Pass band:** exact pair-set equality in every case (`pairs_match=true`).
- **Current result (run):** `uniform_18` 5832 atoms / 16524 pairs and
  `polydisperse_18` 5832 atoms / 4813 pairs, both `pairs_match=true`, and both
  pair counts identical across the two runs; exit **0** each time. The un-gated
  build times differ between runs, as expected: `571851`/`620847 ns`
  (speedup `0.921`) and `1034899`/`1032468 ns` (speedup `1.002`) in the first
  run; `526272`/`587988 ns` (speedup `0.895`) and `963148`/`968804 ns`
  (speedup `0.994`) in the re-run.
- **Honest read:** the correctness gate is exact and is the right one. The timing
  numbers are not a gate and are currently unflattering — the SIMD-requested path
  came out 8–11% *slower* than scalar on the uniform case in both runs, and
  within noise of scalar on the polydisperse case, which the committed figure
  shows but neither README states as a finding. Note also that regenerating the
  figure changes committed bytes on every run, because the plot carries those
  timings, so it is a machine-specific artifact rather than a stable reference;
  the figure committed here is the first run's.

![neighbor distance kernel validation](neighbor_hot_path/plots/neighbor_hot_path.png)

### Smoke examples with no pass band

Two registered examples assert nothing and are listed for completeness, so this
inventory covers all 17 example directories (16 registered `[[example]]`
entries plus `particleswith_queries`, which has no `main.rs`):

- [`minimal_sim`](minimal_sim/) — minimal substrate plugin assembly.
  `cargo run --release --example minimal_sim` exits **0** (run). No band; a
  compile-and-start smoke test.
- [`output_wiring`](output_wiring/) — end-to-end `soil_print` thermo rows, dump
  frames and the public print extension API.
  `cargo run --release --example output_wiring` exits **0** (run). No band and no
  comparison against expected output, so it detects a panic or a missing
  registration but not a wrong value. The `soil_print` unit tests are what
  actually check content.

---

## Performance harness

### BROKEN — neighbor and communication profile

[`neighbor_comm_profile`](neighbor_comm_profile/) records timing, allocation and
communication counters for `sort_atoms_by_bin`, `borders`, `forward_comm`,
`reverse_comm` and the neighbor build, on committed serial and 2-rank layouts.

- **Pass band:** all five phases must appear for both layouts (it is a profiling
  harness, so there is no numerical band by design).
- **Last recorded result (committed `data/profile_summary.csv`):** serial
  `neighbor_build` mean `455605 ns`, `borders` `123412 ns`, `forward_comm`
  `2836 ns`, `reverse_comm` `1872 ns`, `sort_atoms_by_bin` `36532 ns` at
  `nlocal = 4096`; `mpi_x2` rank 0 `borders` `136095 ns` with `160` p2p messages
  and `348320` f64 words.
- **Current result (run):** **BROKEN.** `cargo build --release --example
  neighbor_comm_profile` exits **101** with three errors: `E0070` (assignment to
  `nlocal()`/`natoms()`) at `main.rs:382` and `:383`, and
  `E0596: cannot borrow data in an index of AtomColumn<[f64; 3]> as mutable` at
  `main.rs:229`. The sweep exits **101**.
- **Honest read:** the committed CSV has no provenance in the repository — no
  machine, no date, no toolchain — so it cannot be compared with a new
  measurement even once the example is repaired. As a performance record it is
  already expired; it is listed here only so the broken state is visible.

![neighbor/comm profile](neighbor_comm_profile/plots/neighbor_comm_profile.png)

*Committed figure: mean time by phase for the serial and 2-rank MPI layouts.
Stale, machine-unknown, and the executable no longer compiles.*

---

## Test suite and build gates

### Unit and integration tests

| Crate | Tests | Debug | Release |
|---|---|---|---|
| `soil_core` (lib) | 148 | pass | **1 fail** |
| `soil_core` (`tests/query_hot_loop.rs`) | 1 | pass | pass |
| `soil_deform` | 28 | pass | pass |
| `soil_derive` | 0 | — | — |
| `soil_fixes` | 6 | pass | pass |
| `soil_print` | 15 | pass | pass |
| `soil_verlet` | 6 | pass | pass |

- **Current result (run):** `cargo test --workspace --lib --tests` exits **0**
  (203 lib tests + 1 integration test). `cargo test --release --workspace --lib
  --tests` exits **101**; it stops at the `soil_core` binary, so the release
  column above comes from the `--no-fail-fast` re-run, in which every other test
  binary passes (`soil_deform` 28, `soil_fixes` 6, `soil_print` 15,
  `soil_verlet` 6, `query_hot_loop` 1).
- **The release failure:**
  `atom::tests::debug_boundary_check_reports_extension_row_desynchronization`
  reports `test did not panic as expected at crates/soil_core/src/atom.rs:2302`.
  The cause is structural, not a physics regression:
  `debug_assert_particle_invariant` is `#[cfg(debug_assertions)]` and compiles to
  a no-op in release (`crates/soil_core/src/atom.rs:403`), so a
  `#[should_panic]` test of it can never pass in release.
- **Honest read:** two separate facts worth stating plainly. (1) `cargo test
  --release` — the command any CI would run for a release gate — is red on
  `main`. (2) More importantly, the row-desynchronization safety net it tests is
  *absent from release builds entirely*, and release is how every example and
  every production run is built. The invariant is checked where it is cheap and
  unchecked where it matters.

Note also that `cargo test --workspace` (without `--lib --tests`) exits **101**,
because it builds the examples and four of them no longer compile. The narrower
invocation above is what currently passes.

### Example compile matrix

`cargo build --release --examples` exits **101**. Per example (`cargo build
--release --example <name>`, default features = `mpi_backend` +
`precision-double`):

| Example | Exit |
|---|---|
| `output_wiring`, `free_fall`, `lj_dimer`, `minimal_sim` | 0 |
| `tree_farfield_proof`, `dsmc_thermal_relaxation`, `orbit_nbody_gravity` | 0 |
| `neighbor_hot_path`, `atomdata_row_contract`, `particle_store_facade`, `typed_system_labels` | 0 |
| `virial_thermo_crossrank` | 0 |
| `overlap_forward_validate` | **101** |
| `exchange_multihop_gate` | **101** |
| `polydisperse_neighbor_rebuild` | **101** |
| `neighbor_comm_profile` | **101** |

12 of 16 registered examples build; all 4 failures are the MPI ones, and all 4
are the same post-lockdown API drift.

### Precision modes

`soil_core`, `soil_print` and `soil_verlet` each offer `precision-double`,
`precision-mixed` and `precision-single`.

- **Libraries (run):** `precision-single` and `precision-mixed` both build, exit
  **0** each.
- **Examples (run):** both exit **101**. `particle_store_facade` is the only
  registered example with no `required-features` guard, and it writes `f64`
  literals into `atoms.pos` (`main.rs:40`), giving
  `E0308: expected f32, found f64`. The other 15 examples are correctly gated to
  `precision-double` and are simply skipped.
- **`soil_core` tests (run):** both exit **101**, failing
  `comm::tests::forward_comm_overlap_matches_forward_comm_and_runs_closure` at
  `crates/soil_core/src/comm.rs:2449` — `assertion left == right failed: ghost
  velocity copied from owner, left: 0.10000000149011612`. The test asserts exact
  equality against a `0.1` literal, which is not representable in `f32`.
- **Honest read:** the two non-default precision modes are advertised features
  with no passing gate. Both failures look like test/manifest assumptions rather
  than substrate defects — but "looks like" is exactly what a gate is for, and
  there is no gate, so the mixed and single precision paths are effectively
  unverified. Mixed precision is the mode a future device path would most likely
  want.

### Documentation build

`cargo doc --no-deps --workspace --no-default-features --features
precision-double` exits **0** (run).

### There is no CI

Commit `66271bf` ("cleanup: simplify repository scaffolding", 2026-07-19)
deleted `.github/workflows/ci.yml`, `docs.yml` and `docs-coverage.yml`. Nothing
has replaced them, so **no gate in this document is enforced automatically** —
which is how four examples came to stop compiling in the first place. For the
record, the deleted workflow ran `cargo build --workspace --all-targets`,
`cargo test --workspace`, `cargo run --release -p soil_core --example
tree_farfield_proof` and `python3
crates/soil_core/examples/overlap_forward_validate/sweep.py`; the last two paths
had already been invalidated by the move of examples to the repository root, so
CI was stale before it was removed.

---

# Missing verification

Ranked by risk, highest first, and emitted as `FOLLOWUP` lines for the planner.
These are verification gaps; the scientific gaps are listed at the end of
[`VALIDATION.md`](VALIDATION.md). Note that the first item is a *repair*, not a
new band: it must restore the existing pass bands exactly as written, and record
a FAIL honestly if a repaired gate does not meet its original band.

One cross-reference, because it is a correctness finding rather than a missing
benchmark and is easy to lose between the two documents: `cached_max_cutoff` and
`ghost_cutoff` are computed only at `PostSetup`, so a case that creates its
particles after `prepare()` silently searches `bin_size` instead of its declared
cutoff. It is item 9 of [`VALIDATION.md`](VALIDATION.md)'s missing-validation
list, with the evidence and its own `FOLLOWUP` line.

**1. Four MPI validation examples do not compile.** Highest priority: these are
existing gates with existing bands, and three of them are the only executable
evidence for SOIL's parallel correctness claims.

    FOLLOWUP: goal=soil-repair-mpi-examples repo=soil track=code-health title="Repair the four examples broken by the particle-store lockdown (overlap_forward_validate, exchange_multihop_gate, polydisperse_neighbor_rebuild, neighbor_comm_profile) to use the ParticleStore/accessor API; do not change any pass band, re-run each sweep on 1/2/4 ranks, and record a FAIL honestly if a repaired gate misses its original band"

**2. There is no CI, so nothing enforces any gate.** A workflow that builds all
targets, runs the test suite, and runs the sweeps that do not need MPI would have
caught the lockdown drift the day it landed.

    FOLLOWUP: goal=soil-ci-gate repo=soil track=code-health title="Add .github/workflows/ci.yml for soil: cargo build --workspace --all-targets, cargo test --workspace, cargo test --release --workspace, the precision-single/mixed library builds, and the non-MPI validation sweeps with exit codes checked individually; install OpenMPI and run the MPI sweeps on 2 and 4 ranks once goal soil-repair-mpi-examples has landed"

**3. The row-desynchronization invariant is absent from release builds.** The
check that prevents communication from indexing a mismatched extension row is
`#[cfg(debug_assertions)]`, and the test of it is red in release. Either the
invariant should hold in release (at a stated cost), or the test should be
debug-only and the limitation documented at the call sites — but the choice
should be deliberate and gated.

    FOLLOWUP: goal=soil-release-row-invariant repo=soil track=code-health title="Decide and gate the particle row-invariant check in release builds: either promote debug_assert_particle_invariant to an always-on boundary check with a measured cost from examples/neighbor_comm_profile, or restrict the should_panic test to debug and document in VERIFICATION.md that release builds carry no row-desync net; make cargo test --release --workspace green either way"

**4. No decomposition-invariance gate for a moving system.** DIRT's
`bench_mpi_decomposition` is the model: identical runs at several
decompositions, compared on identity, count, momentum, energy, positions and
velocities.

    FOLLOWUP: goal=soil-bench-mpi-decomposition repo=soil track=sim-gap title="examples/bench_mpi_decomposition: run an identical LJ gas at 1x1x1, 2x1x1 and 2x2x1 and compare particle identity, count, total momentum, total energy, positions and velocities against the single-rank trajectory to a stated FP floor; this exercises migration, borders and neighbor rebuild under decomposition, which no current SOIL gate does"

**5. No convergence ladder for the integrator or for finite size.** See item 1 of
the `VALIDATION.md` followups for the physics side; the verification side is the
resolution ladder itself.

    FOLLOWUP: goal=soil-bench-convergence repo=soil track=sim-gap title="examples/bench_convergence: timestep, particle-count and box-size ladders for a SOIL LJ gas, checking self-convergence toward the finest dt, largest N and largest box, mirroring dirt/examples/bench_convergence; report the fitted dt order and gate it at 2.0 +/- 0.1"

**6. No determinism or restart-trajectory gate.** Restart is unit-tested in
process; nothing checks a checkpoint/resume trajectory, a same-seed byte
comparison, or a restart across a changed rank count.

    FOLLOWUP: goal=soil-bench-restart-determinism repo=soil track=sim-gap title="examples/bench_restart_determinism: byte-compare an uninterrupted SOIL trajectory, a checkpoint/resume trajectory and an independent same-seed twin, and additionally write a restart on 4 ranks and resume it on 2, gating per-atom state continuity and a state digest"

**7. The precision-mixed and precision-single paths have no passing gate.**

    FOLLOWUP: goal=soil-precision-gate repo=soil track=code-health title="Make precision-single and precision-mixed verifiable: add required-features = [\"precision-double\"] to the particle_store_facade example entry so --features precision-single --examples builds, replace the exact 0.1 literal comparison in comm::tests::forward_comm_overlap_matches_forward_comm_and_runs_closure with a precision-aware tolerance, and record the three precision modes as a build+test matrix in VERIFICATION.md"

**8. The committed performance baselines have no provenance.** `data/profile_summary.csv`
records no machine, date or toolchain, so it cannot be compared with a future
measurement.

    FOLLOWUP: goal=soil-perf-baseline-provenance repo=soil track=code-health title="Have neighbor_comm_profile stamp machine, date, toolchain, grass revision and CPU model into data/profile_summary.csv and its README, and state explicitly that the committed row is a single-machine record rather than a gate"

**9. Dependency resolution is not pinned.** `Cargo.lock` is gitignored and all
`grass_*` dependencies float on `branch = "main"`, so no result in these
documents is exactly reproducible and a `grass` change can break SOIL silently.

    FOLLOWUP: goal=soil-pin-grass-rev repo=soil track=code-health title="Make soil results reproducible: either commit Cargo.lock for the soil-bin root package or pin the grass_* workspace dependencies to a reviewed rev, and record the pinned revision in VERIFICATION.md so the numbers there can be reproduced"

**10. Validation reference data lives in a gitignored directory.** The analytic
reference for the only MPI validation that still runs
(`examples/virial_thermo_crossrank/data/reference.csv`) is matched by
`.gitignore:10` (`**/data/`) and is tracked only because it was force-added.
Existing tracked files still diff normally, so this is not a present defect; the
risk is that the next benchmark's reference input needs `git add -f` and is easy
to leave out of the commit entirely.

    FOLLOWUP: goal=soil-unignore-reference-data repo=soil track=code-health title="Stop gitignoring validation reference data: narrow .gitignore's **/data/ and *.csv rules, or move reference inputs to a reference/ directory that is not ignored, so examples/virial_thermo_crossrank/data/reference.csv and any future analytic reference is tracked without git add -f while sweep-generated CSVs stay ignored"
