# soil_core

Core simulation infrastructure for SOIL: particle storage, MPI domain decomposition, communication, neighbor lists, and spatial regions. TOML loading, the multi-stage run loop, the App/Plugin framework, and the MPI abstraction live in the [grass](https://github.com/SueHeir/grass) workspace; this crate re-exports them so existing `use soil_core::{Config, RunPlugin, ...}` keeps working.

This crate is method-agnostic — it knows nothing about physics. DEM-specific extensions (`DemAtom`, contact and force models) live in the [dirt](https://github.com/SueHeir/dirt) crates.

## What It Does

Provides foundational systems for particle-based simulations:

- **Per-atom storage** (`Atom`, `AtomData` trait): struct-of-arrays with extensible per-atom fields registered by plugins via the `AtomDataRegistry`, including MPI forward/reverse/exchange pack-unpack and restart serialization
- **Domain decomposition & boundaries** (`Domain`, `DomainConfig`, `BoundaryType`): box geometry, MPI splitting, periodic/fixed/shrink-wrap conditions
- **Communication wiring** (`CommunicationPlugin`): ghost/border exchange and forward/reverse comm on top of `grass_mpi::CommBackend` (single-process fallback included)
- **Neighbor lists** (`NeighborPlugin`): cell-list construction of pairwise neighbors; `SkipPairListPlugin` keeps the bins and leaves out the pair list when nothing in the app requires `"neighbor_list"`
- **Bond topology** (`BondStore`, `BondPlugin`): per-atom bond lists with 1-2/1-3 pair exclusions
- **Groups** (`Group`, `GroupRegistry`, `GroupPlugin`): named atom subsets defined over types and regions. Membership follows the particle through sorting, migration and restart. A static region group (`dynamic = false`) keeps the atoms selected at setup, and atoms inserted later never join it. A restart gives it back its members if its name and filters are unchanged, whatever the order of the `[[group]]` list; a new or edited group selects from the restarted positions, and the log names it. Static region groups must be among the first 52 groups; type-only groups include later insertions of that type
- **Spatial regions** (`Region`): Block, Sphere, Cylinder, Cone, Plane, Union, Intersect with point-containment, random-point, and surface-distance queries
- **Virial stress** (`VirialStress`, `VirialStressPlugin`): per-pair accumulation of the stress tensor
- **Schedule phases** (`ParticleSimScheduleSet`): ordered system sets for the per-step particle loop
- **Re-exports from grass:** `Config`, `InputPlugin`, `RunPlugin`, `RunConfig`, `StageConfig`, `StageOverrides`, `ScheduleSetupSet`, `CommBackend`, etc.

## Key Types

| Type | Purpose | Defined in |
|------|---------|-----------|
| `Atom` | Core per-atom fields in struct-of-arrays layout | `soil_core` |
| `AtomData` | Trait to register plugin-specific data (e.g., `DemAtom`) | `soil_core` |
| `AtomDataRegistry` | Manages atom extensions with MPI pack/unpack | `soil_core` |
| `Domain` | Box geometry, bounds, periodicity | `soil_core` |
| `Region` | Spatial primitives for groups and insertion | `soil_core` |
| `GroupRegistry` | Named atom subsets resolved from regions | `soil_core` |
| `BondStore` | Per-atom bond topology and pair exclusions | `soil_core` |
| `VirialStress` | Accumulated virial stress tensor | `soil_core` |
| `CommBackend` | Abstraction over MPI or serial communication | `grass_mpi` (re-exported) |
| `Config` | TOML table with typed deserialization | `grass_io` (re-exported) |
| `RunConfig` / `StageConfig` | Multi-stage run + per-stage overrides | `grass_io` (re-exported) |

## Quick Start

`soil_core` is the substrate; a runnable simulation is assembled by a physics
tier such as [dirt_core](https://github.com/SueHeir/dirt):

```rust
use dirt_core::prelude::*;

let mut app = App::new();
app.add_plugins(CorePlugins)
   .add_plugins(GranularDefaultPlugins);
app.run();
```

Plugins register per-atom data through the `AtomDataRegistry`; use `#[derive(AtomData)]` (from `soil_derive`) to extend `Atom` with custom fields.

## The `AtomData` contract

Every extension column must remain row-aligned with `Atom`. Register an
extension once, then let `ParticleStore` perform structural changes so core and
extension rows are inserted, migrated, permuted, removed, and restarted as one
transaction.

The generated communication hooks have distinct meanings:

- migration `pack` / `unpack` moves every field from one owner to another;
- `#[forward]` fields are overwritten from owners onto ghosts;
- `#[reverse]` fields are added from ghosts back to owners;
- `#[zero]` fields are reset before accumulation.

The canonical distributed step is therefore:

```text
zero accumulators -> forward owner state -> compute -> reverse contributions -> integrate
```

Use `#[forward]` for state a neighboring rank must read, `#[reverse] #[zero]`
for contributions computed on ghosts, and no communication attribute for
owner-only state that merely migrates with its particle. Never resize an
extension column independently of the particle store.

## Particle-store migration

`ParticleStore` is the public structural boundary for `Atom` plus registered
`AtomData` columns. Use it for insertion, removal, ghost rebuilding, spatial
permutation, migration, and restart replacement. The matching raw operations
are crate-private, preventing a caller from changing core and extension row
counts independently. The extension trait's row-changing callbacks are also
`unsafe`, so a safe `AtomDataRegistry::get_mut` borrow retains existing-row
kernel access but cannot invoke a structural callback. Force and analysis
kernels retain direct SoA access to existing rows, including `ParticlesWith`
views; changing a value in an existing row is not a structural operation.

Downstream code that only reads ownership should use `Atom::nlocal()`,
`Atom::nghost()`, and `Atom::natoms()`. Register a late extension with
`AtomDataRegistry::register_for_atoms(data, &atom)` so its default rows are
backfilled against the live core store; do not supply a separate row count.
Only extension-free test fixtures may use `Atom::set_layout_unchecked`, and
must establish a complete core layout before any extension is registered.

## Features

- `mpi_backend` (default): Enable MPI; disable for serial-only builds
- `precision-double` (default): `Real = f64`, `Accum = f64`
- `precision-mixed`: `Real = f32`, `Accum = f64`
- `precision-single`: `Real = f32`, `Accum = f32`

## License

MIT OR Apache-2.0
