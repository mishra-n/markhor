# Running many galaxies

`markhor run` handles one target file. `markhor batch` runs many, each as its own `markhor run`
process, several at a time.

```bash
markhor batch run targets/a.yaml targets/b.yaml -j 4     # these files
markhor batch run targets/ -j 4                          # every *.yaml under a directory
markhor batch run targets/ --dry-run                     # only say what would run
markhor batch status targets/                            # one line per target, one column per stage
```

`batch run` takes the options of `markhor run`:

| Option | Meaning |
|---|---|
| `-j N`, `--jobs N` | targets at a time (default: `batch.jobs` in the settings, else 1) |
| `--stages A B` | only these stages |
| `--with-deps` | also what `--stages` depends on |
| `--from S` | stage S and everything after it |
| `--until S` | stage S and everything before it |
| `--force` | rerun stages even when they are fresh |
| `--keep-going` | within a target, continue past a failed stage |
| `--interval S` | seconds between progress tables (0: none) |

What to expect:

- Stages that are already fresh are skipped, so rerunning a batch after a failure only redoes
  what is missing.
- Each target runs with one numerical thread, so `-j` targets use about `-j` cores.
- Each target's output is saved in `<output_root>/<target>/run_<timestamp>.log`, and each stage
  keeps its own `stage.log`.
- A target that another run is already working on is reported as locked and left alone.
- Two files with the same `target.name` would share a run directory; the second is refused.
- The exit code is 0 only if every target finished.

`batch status` prints `ok` (fresh), `stale` (needs a rerun), `FAILED`, `n/a` (the stage does not
apply to this target) or `-` (never run).

For anything more elaborate, each target is independent, so any job scheduler can call
`markhor run <target.yaml>` directly.
