# soil_print

Output systems for [SOIL](https://github.com/SueHeir/soil) simulations: periodic console logging, dump files, restart checkpoints, and ParaView visualization.

## What it does

`PrintPlugin` registers four independent output subsystems, each configured by its own TOML section and active only when its interval is non-zero (thermo defaults to every 100 steps):

| System  | TOML section | Description                                                              |
|---------|--------------|--------------------------------------------------------------------------|
| Thermo  | `[thermo]`   | Periodic console metrics with configurable columns                        |
| Dump    | `[dump]`     | Per-atom snapshots in CSV (`text`), `binary`, or `lammps` (`.lammpstrj`)  |
| Restart | `[restart]`  | Checkpoint files (`bincode` or `json`) for resuming simulations           |
| VTP     | `[vtp]`      | ParaView-compatible `.vtp` visualization files                            |

Built-in thermo columns: `step`, `atoms`, `ke`, `temp`, `neighbors`, `walltime`, `stepps`. Any column may use `"compute/group"` syntax (e.g. `"ke/mobile"`) to filter by a named atom group, `neighbors` shows `N/A` when `SkipPairListPlugin` turns the pair list off, and any value pushed via `Thermo::set` is also available as a column. When `VirialStress` is present, `virial_xx`…`virial_yz` columns are published automatically.

Atoms outside a fixed face are removed. The first thermo row after that is preceded by one message on stderr with their number over all ranks; there is none with `thermo = 0`.

## Key types

| Type | Role |
|------|------|
| `PrintPlugin` | Registers all four output systems |
| `Thermo` | Runtime thermo state; push custom values via `.set(name, value)` |
| `ThermoConfig` / `DumpConfig` / `RestartConfig` / `VtpConfig` | TOML config structs |
| `DumpRegistry` | Register per-atom scalar/vector columns and custom dump formats for dump + VTP |
| `DumpFrame` / `BoxInfo` | Frame of per-atom data and box bounds handed to format writers |

Dump output supports `per_rank` (one file per MPI rank vs. a single gathered file on rank 0) and `ghost` (include halo atoms, flagged with an `IsGhost` column). Plugins extend dump/VTP columns with `DumpRegistry::register_scalar` / `register_vector`, and add new dump formats with `DumpRegistry::register_format`.

## Configuration

```toml
[thermo]
columns = ["step", "atoms", "ke", "temp", "walltime", "stepps"]

[dump]
interval = 5000
format = "text"     # "text" (CSV), "binary", "lammps", or a plugin-registered format
per_rank = false    # true: one file per rank (no gather)
ghost = false       # include ghost (halo) atoms

[restart]
interval = 10000
format = "bincode"  # or "json"
read = false        # read the latest restart file at startup

[vtp]
interval = 500
```

Per-stage `[[run]]` overrides (`thermo`, `dump_interval`, `restart_interval`, `vtp_interval`) take precedence over these defaults, and `save_at_end = true` on a stage writes dump + restart files when that stage ends.

## Usage

```rust,ignore
use soil_print::PrintPlugin;

app.add_plugins(PrintPlugin);
```

Restart files automatically save and restore all `AtomData` extensions registered with the `AtomDataRegistry`. A restart must register the same extensions in the same order; a different number of them is refused. Restart on the same number of ranks: each rank reads its own file of the newest step, and every file records how many ranks wrote it. If a file is missing, cannot be read or is from another number of ranks, all ranks stop with a message that names it. The run starts afresh only if no rank has a file. Older files without the record are still read; there the tags of the particles show a mixture of runs, except if all tags are 0 or a left-over file holds a single particle.

Steps count from 0. A file is named after the last step done, and the resumed run continues with the next number, so its output files and intervals match those of an uninterrupted run.

The contact cutoff, halo and neighbor bins are computed again from the atoms of the restart file, so the log of a resumed run shows them twice. The config need not insert any atoms.

### Groups across a restart

The `[[group]]` list may change between writing and reading a restart file. Static region groups (`dynamic = false`) are matched by name and definition (types and region), not by position in the list:

| Group in the restarted run | Members |
|----------------------------|---------|
| Same name and definition as in the file | the saved members, wherever they are now |
| New, or its definition changed | selected from the restarted positions; the log names the group |
| Any, and the file holds no membership (written before this was saved) | selected from the restarted positions; the log names the group |
| Removed | ignored |

Dynamic and type-only groups are always evaluated from the current atoms. Files of different ranks that disagree about a group stop the run. A later `[[run]]` stage that redefines a group saves the redefinition, while a restart begins at the first stage, so such a group counts as changed.

## License

MIT OR Apache-2.0
