# group_restart

MPI restart test: static region groups must keep their members across a
checkpoint, however the `[[group]]` list is edited in between.

Each rank count writes checkpoints from a 40-step run in which atoms change rank
and cross the group boundaries, then restarts for another 40 steps with

- the same groups;
- the groups reordered behind a new type group;
- one group removed and another added first;
- a changed region;
- all static groups removed;
- a checkpoint that holds no membership.

After every step the membership of all atoms must equal the set selected at the
original setup, or, for new and changed groups, the set selected by the
checkpointed positions. The cases run in both plugin orders and both file
formats, with atoms everywhere and with half of the box empty so that some ranks
own none. Ranks whose files disagree about a group must all stop with an error
that names it.

```sh
cargo build --release --example group_restart
for ranks in 1 2 4; do
  mpirun --oversubscribe -n "$ranks" target/release/examples/group_restart
done
```

PASS means every run exits with status 0 and reports `RESULT 0 failing cases`.
All ranks must share the system temporary directory.
