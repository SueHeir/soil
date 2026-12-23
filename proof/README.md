# SOIL Formal Proofs (`Lean 4`)

Machine-checked Lean 4 proofs (zero `sorry`, standard Lean axioms only) of SOIL's LAMMPS-style MPI parallelization and particle-method invariants.

## Modules

| Module | Rust Anchor | Properties Proved |
|---|---|---|
| `SoilProof.Exchange` | `crates/soil_core/src/comm.rs`, `domain.rs` (`exchange`, `pbc`) | 6-face particle conservation, unique ownership across arbitrary `Px × Py × Pz` grids, multi-hop termination in `≤ max(Px, Py, Pz)` sweeps |
| `SoilProof.Borders` | `crates/soil_core/src/comm.rs` (`borders`) | Sequential `X → Y → Z` halo completeness across all 26 neighboring subdomains (faces, edges, corners, periodic images) within `ghost_cutoff`, for `ghost_cutoff` up to the sub-domain width (one hop per axis) |
| `SoilProof.ForceEquiv` | `crates/soil_core/src/comm.rs` (`forward_comm`, `reverse_comm`, `forward_comm_overlap`) | Newton's 3rd law half-list, assumed to hold each pair once, + reverse `Z → Y → X` `reverse_comm` equals 1-rank serial force sums; overlap comm equivalence |
| `SoilProof.NeighborList` | `crates/soil_core/src/neighbor/{rebuild,pair_list,csr}.rs` | Polydisperse Verlet skin criterion completeness (`disp_i < (skin − 1)·r_i`), half-list exact-once coverage of local pairs; which rank lists a local-ghost pair is tested, not proved |
| `SoilProof.ParticleStore` | `crates/soil_core/src/atom.rs` (`ParticleStore`, `AtomDataRegistry`) | SoA column row-alignment across all structural ops, `0..nlocal` / `nlocal..nlocal+nghost` ownership partition, transactional rollback exactness |
| `SoilProof.Verlet` | `crates/soil_verlet/src/lib.rs` (`initial_integration`, `final_integration`) | Velocity-Verlet time-reversibility, symplectic volume preservation (`det J = 1`), exact linear & angular momentum conservation |
| `SoilProof.Octree` | `crates/soil_core/src/tree.rs` (`Octree`) | Near/far traversal disjoint cover (every particle counted exactly once) and Barnes-Hut MAC well-separation (`s / d < θ`) |

## Verify

```bash
cd proof
lake build
```
