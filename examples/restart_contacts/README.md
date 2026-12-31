# restart_contacts

MPI restart test: a resumed run must keep every contact, whatever its config
inserts.

240 repelling spheres run for 200 steps. The run is then resumed from the
checkpoint in the middle, once with the insertion still in the config and once
without it. Positions, velocities, contact cutoff and halo width must equal those
of the uninterrupted run at the end, for

- bins narrower than the contact cutoff;
- bins wider than the contact cutoff;
- a halo that a plugin widened.

```sh
cargo build --release --example restart_contacts
for ranks in 1 2 4; do
  mpirun --oversubscribe -n "$ranks" target/release/examples/restart_contacts
done
```

PASS means every run exits with status 0 and reports `RESULT 0 failing cases`.
All ranks must share the system temporary directory.
