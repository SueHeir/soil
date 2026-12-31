# SOIL Validation Examples

Validation examples live under top-level `examples/`, matching the DIRT layout.
Crate directories contain library code only.

## atomdata_row_contract

Exact row-count contract validation for late extension registration and a
malformed manual multi-column store. The accepted store must have three rows;
the malformed store's hidden two-row column must be rejected.

![AtomData row contract](atomdata_row_contract/plots/atomdata_row_contract.png)

## particle_store_facade

Executable validation and measured representative communication path for the
new synchronized `ParticleStore` facade.  It checks transactional local
construction, exact core-plus-extension parity for a framed multi-record
migration, and all-or-nothing rollback for a trailing-payload failure.

![ParticleStore facade communication validation](particle_store_facade/plots/particle_store_facade.png)

## particleswith_queries

Generic `ParticlesWith` typed extension-query validation: tuple order and
mutability, optional data, preparation errors, scheduler resource access, and
a zero-allocation hot-loop guard.

![ParticlesWith query validation](particleswith_queries/plots/particleswith_queries.png)

## typed_system_labels

Typed scheduler-label compatibility matrix for the required `PBC` and
`SORT_ATOMS -> BORDERS` seams. It compares observed schedule organization
against the declared accept/reject contracts.

![typed scheduler-label compatibility matrix](typed_system_labels/plots/typed_system_labels_matrix.png)

## virial_thermo_crossrank

MPI validation that `VirialStress` pair-force contributions reach the
`soil_print` thermo columns through a global reduction. The same declarative
pair-force tensor is checked against the analytic result on 1, 2, and 4 ranks.

![virial thermo cross-rank validation](virial_thermo_crossrank/plots/virial_thermo_crossrank.png)

## overlap_forward_validate

MPI validation that overlapped forward communication matches the baseline path
to the FP floor on 1, 2, and 4 ranks while doing measured interior work before
boundary work. The same sweep compares opt-in f32 forward ghost position/velocity
communication against the default f64 path.

![overlap forward validation](overlap_forward_validate/plots/overlap_forward_validate.png)

![f32 forward drift](overlap_forward_validate/plots/f32_forward_drift.png)

## rank_differential

MPI differential test, run in CI on 1, 2 and 4 ranks: neighbor pairs, forces,
trajectories and static group membership must match a serial run for unequal
radii, fixed and periodic boundaries, and cutoffs below and above the sub-domain
width, also when local atoms lie outside their sub-domain. The serial pair set
is itself checked against brute force.

## group_restart

MPI restart test, run in CI on 1, 2 and 4 ranks: static region groups must keep
their members when atoms change rank before and after a checkpoint, for
unchanged, reordered, added, removed and edited groups, for checkpoints without
membership, and with ranks that own no atoms.

## restart_contacts

MPI restart test, run in CI on 1, 2 and 4 ranks: a run resumed from a checkpoint
must match the uninterrupted run, also when its config inserts no atoms, for bins
narrower and wider than the contact cutoff and for a halo widened by a plugin.

## insertion_rollback

MPI test, run in CI on 1, 2 and 4 ranks: when an extension fails in the middle of
an insertion on one rank, every value on every rank must stay as it was, and the
run must then match, bit for bit, one in which nothing failed.

## exchange_multihop_gate

MPI release-build validation that a required two-rank atom migration stops with
a hard, actionable exchange error instead of leaving a local atom outside its
owner subdomain.

![exchange multihop gate](exchange_multihop_gate/plots/exchange_multihop_gate.png)

## neighbor_hot_path

Validation and microbenchmark for the neighbor distance kernel. Checked-in
uniform and polydisperse layouts compare SIMD-requested neighbor pairs against
the scalar pair set, then report per-build timing.

![neighbor distance kernel validation](neighbor_hot_path/plots/neighbor_hot_path.png)

## tree_farfield_proof

Octree near/far partition and far-field proof against brute-force references:
exact near pairs, convergent `1/r` treecode accuracy, and sub-quadratic
interaction-count scaling.

![tree far-field proof](tree_farfield_proof/plots/tree_farfield_proof.png)

## orbit_nbody_gravity

ORBIT octree gravity demonstration checked against the analytic two-body
Kepler period, a max-energy-drift tolerance, and a theta `4.0` negative
control.

![ORBIT N-body gravity validation](orbit_nbody_gravity/plots/orbit_nbody_gravity.png)

## dsmc_thermal_relaxation

Homogeneous Maxwell-molecule DSMC thermal-relaxation check against the BGK
`exp(-tau)` anisotropy decay reference, with the stochastic final-ratio and
fitted-rate gates shown in the committed figure.

![DSMC thermal relaxation](dsmc_thermal_relaxation/plots/dsmc_thermal_relaxation.png)
