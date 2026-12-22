# rank_differential

MPI differential test: a decomposed run must give the same physics as a serial
one. Each rank count runs every combination of

- radii that are mixed, or segregated so that single ranks see one size only;
- fixed and periodic boundaries;
- a largest cutoff below and above the sub-domain width (one hop and several);
- half (`newton = true`) and full neighbor lists.

Every five steps of a 60-step run with a linear repulsion, the test compares the
gathered neighbor pairs, including periodic images, with the serial run. Each
pair must appear exactly once (twice in full lists). Positions and forces must
agree within `1e-9`, and a static region group must keep its members while
atoms change rank. The first serial pair set is checked against brute force.

```sh
cargo build --release --example rank_differential
for ranks in 1 2 4; do
  mpirun --oversubscribe -n "$ranks" target/release/examples/rank_differential
done
```

PASS means every run exits with status 0 and reports `RESULT 0 failing cases`.
A mismatch prints `RESULT FAIL` with the case and the number of missing and
spurious pairs.
