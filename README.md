# SOIL: Substrate for Off-lattice Interacting Lagrangians

[![CI](https://github.com/SueHeir/soil/actions/workflows/ci.yml/badge.svg)](https://github.com/SueHeir/soil/actions/workflows/ci.yml)
[![Lean 4 Proofs](https://github.com/SueHeir/soil/actions/workflows/lean.yml/badge.svg)](https://github.com/SueHeir/soil/actions/workflows/lean.yml)
[![Miri](https://github.com/SueHeir/soil/actions/workflows/miri.yml/badge.svg)](https://github.com/SueHeir/soil/actions/workflows/miri.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**Distributed particle-simulation infrastructure: extensible particle storage,
spatial decomposition, communication, neighbor search, integration, and output
without prescribing a force law.**

<!-- disclaimer-banner -->
> **Research-software status:** This ecosystem is AI-authored and under active
> evaluation. GRASS, SOIL, and DIRT are the core architecture and DEM
> implementation; repositories prefixed `dev_` are experimental method
> demonstrations outside the author's domain expertise. Treat claims according
> to their linked evidence and documented limitations. See
> [DISCLAIMER.md](DISCLAIMER.md).
<!-- /disclaimer-banner -->

A particle method should begin with its state and interactions, not a new private
implementation of domain decomposition, ghost exchange, migration, neighbor
lists, restart files, and timestep plumbing. SOIL supplies that reusable
substrate while leaving the scientific model to the library built above it.

## What SOIL provides

- **Extensible particle storage** using structure-of-arrays columns registered
  through the `AtomData` contract.
- **Domains and boundaries** including fixed, periodic, shrink-wrapped, and
  triclinic boxes.
- **Spatial decomposition** with local ownership, particle migration, ghost
  particles, and load-balancing support.
- **MPI communication** for border construction, forward field replication,
  reverse accumulation, and multi-hop exchange.
- **Neighbor search** using spatial bins, configurable skin distances, rebuild
  decisions, and per-particle cutoff support.
- **Particle operations** including regions, groups, stable tags, permutation,
  and virial/kinetic-energy infrastructure.
- **Optional common plugins** for velocity-Verlet integration, box deformation,
  method-neutral constraints, thermo output, visualization, dumps, and restart.
  Resume a run with the same number of MPI ranks that wrote its checkpoint.
- **Precision modes** for double, mixed, and single-precision builds.

SOIL owns no material model or interaction law. Contact mechanics, molecular
potentials, bond laws, and other physics belong in the method-specific tier that
uses the substrate.

## One declaration is the data-movement contract

A method extends each particle with typed columns and declares how those columns
participate in distributed execution:

```rust
use soil_derive::AtomData;

#[derive(AtomData)]
pub struct MethodAtom {
    /// State needed by neighboring ranks: copied from owners to ghosts.
    #[forward]
    pub internal_state: Vec<f64>,

    /// Contributions accumulated on ghosts and returned to their owners.
    #[reverse]
    #[zero]
    pub contribution: Vec<[f64; 3]>,

    /// Owner-only state: migrates with the particle but is not ghosted.
    pub reference_value: Vec<f64>,
}
```

Register the type once, then write the method's kernels as ordinary scheduled
systems. SOIL carries every registered row through insertion, migration,
permutation, ghost construction, communication, and restart.

The field attributes have precise meanings:

- `#[forward]` copies owner values to ghost particles.
- `#[reverse]` reduces ghost contributions back to the owning particle.
- `#[zero]` resets an accumulator before it is reused.
- An unmarked field remains owner-local but still migrates with its particle.

The complete structural invariants and per-step ordering are summarized in the
[`soil_core`](crates/soil_core/README.md) and
[`soil_derive`](crates/soil_derive/README.md) crate references.

## Build a particle method, not another infrastructure stack

A method implemented on SOIL typically supplies:

1. Its additional `AtomData` columns.
2. A force, interaction, or update system over particles and neighbors.
3. A plugin that registers that state and schedules those systems.
4. An integrator and output plugins appropriate to the method.

SOIL supplies the particle store, domain, communication, and neighbor machinery
underneath those choices. [`examples/minimal_sim`](examples/minimal_sim/README.md)
shows the bare plugin assembly, while [`lj_dimer`](examples/lj_dimer/README.md)
adds a complete non-DEM interaction law.

## Local and long-range spatial infrastructure

The mature path is for cutoff-bounded interactions: particles are decomposed by
space, borders produce ghosts, and bin-based neighbor lists find nearby pairs.

`soil_core::Octree` also supplies a physics-agnostic spatial hierarchy with a
near/far partition and monopole aggregation. It is an infrastructure primitive,
not a complete long-range solver. The force kernel, error control, higher
multipoles, and time integration remain the responsibility of the method above
SOIL. The checked [`tree_farfield_proof`](examples/tree_farfield_proof/README.md) and
[`orbit_nbody_gravity`](examples/orbit_nbody_gravity/README.md) examples show
how to use the tree without moving gravity into the substrate.

## Formally Verified Core

Unit tests can check a 2×2×2 rank grid, a handful of periodic crossings, and a few neighbor rebuilds—but they can't exhaustively rule out a missed corner ghost, a lost particle during multi-hop migration, or a subtle double-counted force pair at scale. What actually matters for a distributed particle substrate comes down to two questions:

1. **Does the distributed MPI layer preserve serial physics** across arbitrary `Px × Py × Pz` rank grids, periodic/fixed boundaries, and 26-neighbor 3-D halos?
2. **Do the core particle invariants hold without breaking** across arbitrary particle counts, polydisperse cutoffs, structural rollbacks, and integration steps?

Both are backed by **478 machine-checked Lean 4 theorems** (3,030 kernel-checked declarations, zero `sorry`, standard Lean axioms only):

- **6-face particle migration ([`Exchange.lean`](proof/SoilProof/Exchange.lean)):** Particles are never lost or duplicated across arbitrary `Px × Py × Pz` grids and periodic/fixed axes; every particle reaches its unique owner in at most `max(Px, Py, Pz)` sweeps.
- **26-neighbor 3-D halos ([`Borders.lean`](proof/SoilProof/Borders.lean)):** Sequential `X → Y → Z` border swaps (forwarding both owned atoms and previously received ghosts) cover all 6 faces, 12 edges, and 8 corners within `ghost_cutoff`, including periodic images. The model assumes `ghost_cutoff` is at most the sub-domain width; wider cutoffs relay ghosts over several hops, which [`rank_differential`](examples/rank_differential/README.md) tests against a serial run instead.
- **P-rank MPI ≡ 1-rank serial forces ([`ForceEquiv.lean`](proof/SoilProof/ForceEquiv.lean)):** Evaluating a half neighbor list that holds each pair once, plus reverse-order (`Z → Y → X`) `reverse_comm`, yields the exact same total force on every owned atom as a 1-rank serial run under any antisymmetric pair force, and `forward_comm_overlap` matches synchronous `forward_comm`.
- **Verlet neighbor lists ([`NeighborList.lean`](proof/SoilProof/NeighborList.lean)):** Under SOIL's polydisperse per-atom displacement budget (`disp_i ≤ (skin_fraction − 1)·r_i`), every pair within interaction range `r_i + r_j` is guaranteed in the CSR list, and half-list mode visits every pair of local atoms exactly once. Which rank lists a local-ghost pair is tested against brute force instead, by unit tests and [`rank_differential`](examples/rank_differential/README.md).
- **SoA store & rollback ([`ParticleStore.lean`](proof/SoilProof/ParticleStore.lean)):** Every structural operation preserves column length alignment across `Atom` and all registered `AtomData` extensions and the `0..nlocal | nlocal..nlocal+nghost` ownership partition; mid-operation failures roll back to the exact prior state.
- **Velocity-Verlet integration ([`Verlet.lean`](proof/SoilProof/Verlet.lean)):** Exact time-reversibility, symplectic volume preservation (`det J = 1`), and exact conservation of total linear and angular momentum under central antisymmetric pair forces.
- **Octree near/far partition ([`Octree.lean`](proof/SoilProof/Octree.lean)):** Every particle is counted **exactly once** across the disjoint near-field / far-field cover, every far cell satisfies the Barnes–Hut opening criterion `s / d < θ`, and bottom-up monopoles match exact subtree mass and center of mass.

To verify the Rust implementation itself alongside the proofs, **Miri** executes all five non-MPI crates (`soil_core`, `soil_deform`, `soil_fixes`, `soil_print`, `soil_verlet`) under Stacked Borrows and Tree Borrows—exercising `ParticleStore`, `BondStore`, CSR `Neighbor::pairs`, and `bin_neighbor_list` with zero UB ([`miri.yml`](.github/workflows/miri.yml)), paired with OpenMPI integration tests ([`ci.yml`](.github/workflows/ci.yml)) and Lean 4 kernel axiom checks ([`lean.yml`](.github/workflows/lean.yml)). See [`proof/README.md`](proof/README.md) for the full module index and Rust anchors.

```console
cd proof && lake build
cargo +nightly miri test -p soil_core -p soil_deform -p soil_fixes -p soil_print -p soil_verlet \
  --no-default-features --features precision-double
```

> **Scope note:** The Lean 4 proofs verify formal specifications modeled directly on SOIL's Rust algorithms—not automatic extraction from `rustc` output. OpenMPI's C FFI is verified by multi-rank integration tests rather than Miri, and verifying the particle substrate says nothing about the physical validity of a force model built above it.

## Evidence and boundaries

SOIL's tests focus on invariants that every particle method depends on:

- registered columns remain row-aligned through insertion, sorting, migration,
  and removal;
- neighbor lists match direct reference searches, including triclinic cases;
- forward and reverse communication preserve ownership semantics across ranks;
- periodic, shrink-wrapped, and deforming domains update consistently;
- restart and output paths retain registered particle state.

[`lj_dimer`](examples/lj_dimer/README.md) is a compact end-to-end demonstration
outside DEM: the neighbor list and ghost communication carry a Lennard-Jones
pair across a periodic boundary, and velocity Verlet relaxes it to the analytical
minimum `r = 2^(1/6)σ`, `U = -ε`.

These checks validate substrate behavior. They do not validate an arbitrary
particle method simply because it uses SOIL.

SOIL is not:

- a DEM, molecular-dynamics, SPH, or peridynamics model;
- a mesh or Eulerian field framework;
- a force-law library;
- a promise that every possible particle data structure fits `AtomData`.

## Install and run

You need stable [Rust](https://rustup.rs/). SOIL pulls GRASS during the build.
The quickest start uses the single-process backend with double precision:

```console
git clone https://github.com/SueHeir/soil
cd soil
cargo run --release --example minimal_sim \
  --no-default-features --features precision-double
cargo run --release --example lj_dimer \
  --no-default-features --features precision-double
```

The default features enable MPI and double precision. Use the defaults when an
MPI development toolchain is installed and distributed execution is required.

To build a method on top, depend on the substrate crates you need and assemble
the base plugins (`AtomPlugin`, `DomainPlugin`, `NeighborPlugin`, and
`CommunicationPlugin`). Start from
[`examples/minimal_sim`](examples/minimal_sim/README.md) and add method-specific
state and force systems as a plugin.

## Crate map

| Crate | Role |
|---|---|
| [`soil_core`](crates/soil_core/README.md) | base particle store, `AtomData`, domains, communication, neighbors, regions, groups, and octree |
| [`soil_derive`](crates/soil_derive/README.md) | `#[derive(AtomData)]` and its communication attributes |
| [`soil_verlet`](crates/soil_verlet/README.md) | velocity-Verlet translational integration |
| [`soil_print`](crates/soil_print/README.md) | thermo, VTP and dump output, and restart files |
| [`soil_deform`](crates/soil_deform/README.md) | box deformation, target-size loading, and Lees–Edwards shear |
| [`soil_fixes`](crates/soil_fixes/README.md) | method-neutral position and velocity constraints |

Configuration, validation summaries ([`examples/VALIDATION.md`](examples/VALIDATION.md)),
and runnable guidance live beside the examples. Public API,
parallelism, and model-boundary details live in the crate READMEs and Rust
documentation.

## Ecosystem

The core repositories form a one-way dependency stack:

```text
GRASS   scientific application framework
  └── SOIL   distributed particle infrastructure
        └── DIRT   discrete-element-method physics and applications
```

- [GRASS](https://github.com/SueHeir/grass) provides Apps, scheduling, plugins,
  lifecycle, configuration, and communication abstractions.
- [DIRT](https://github.com/SueHeir/dirt) is the complete DEM implementation
  built on SOIL's particle machinery.

Because SOIL keeps scientific interactions out of the substrate, a method can
also expose its typed state to a larger application. Such composition is an
optional use of the architecture, not SOIL's primary purpose.

## License

MIT OR Apache-2.0
