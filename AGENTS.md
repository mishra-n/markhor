# AGENTS.md

Instructions for AI coding agents working with markhor, either on the package itself or using
it to fit galaxies. Humans should start at [README.md](README.md).

## What this is

markhor takes one galaxy from data to physical properties in a fixed sequence of stages:
astrometry, photometry, spectrum, line fit, bagpipes SED fit, calibrated line fluxes, star-formation
rate, gas-phase metallicity, and a summary figure. One YAML file describes a galaxy. Each stage
writes its products and a manifest into `<output_root>/<target>/<stage>/`, and is rerun only when
its configuration or inputs change.

## Map

| Path | What |
|---|---|
| `markhor/cli.py`, `runner.py`, `stage.py` | command line; runs stages as subprocesses |
| `markhor/registry.py` | the stage list, dependencies, which config sections each stage hashes |
| `markhor/config.py`, `defaults.yaml` | target files, settings, every option with its default |
| `markhor/layout.py` | every product file of every stage |
| `markhor/stages/` | one file per stage, each with `run(ctx)` |
| `markhor/linefit/`, `sed/`, `sfr.py`, `ism.py` | the science code |
| `markhor/phottable.py`, `slitspec.py` | photometry-table and 1-D-spectrum inputs |
| `markhor/demo.py`, `priorcheck.py` | synthetic galaxy; data-set or prior-set check |
| `filters/` | filter curves |
| `docs/` | user documentation (`inputs.md`, `configuration.md`, `stages.md`, `outputs.md`, `priors.md`) |
| `tutorials/` | notebooks |
| `tests/` | pytest |

## Commands

```bash
pip install -e ".[bagpipes,dev]"          # from the clone; see docs/installation.md
pytest -q                                  # about a minute
markhor stages                             # the stage list
markhor demo --out demo                    # synthetic data + two target files + truth.json
markhor run demo/demo_table.yaml           # about five minutes
markhor run TARGET.yaml --from STAGE       # rerun a stage and everything after it
markhor run TARGET.yaml --dry-run          # what would run, and why
markhor status TARGET.yaml                 # per-stage status and freshness
markhor show TARGET.yaml                   # the merged configuration
markhor batch run DIR -j 4                 # many targets
markhor demo --compare demo                # recovered values next to the truth, with kinds
```

## Working with a user's data

1. Find out which route applies: images + segmentation map + cube, or a photometry table + a 1-D
   spectrum, or photometry only. `docs/inputs.md` has the formats.
2. Write the target file from the matching demo file (`markhor demo` writes both). Keep it small:
   only what differs from `defaults.yaml`.
3. Check it loads before running anything: `markhor show TARGET.yaml`. Unknown keys are errors and
   the message names the file.
4. Run with `--dry-run` first. Then run for real. A full run takes minutes (line-fit MCMC, bagpipes
   fit), so start it in the background and read `<run dir>/<stage>/stage.log`.
5. Do not use `--force` to "be safe". Fresh stages are skipped on purpose; forcing repeats long
   fits. Use `--from STAGE` when one stage's code or inputs changed.

## Rules when reporting results

- **Give each number its kind.** A value is `measured`, an `upper` or `lower` limit, or not
  measured at all (`prior_shaped`, `unconstrained`). Use ± only for measured values.
  `docs/priors.md` explains where each product records this.
- **Check the SED parameters against their priors** with `markhor.priorcheck` before quoting them.
  With few bands, age, τ, metallicity and A_V usually return their priors. Say so.
- **Respect the pipeline's limits.** `sfr.json: logsfr_line_kind`, `ism.json: indices.*.kind`,
  `metallicity.flags` and `metallicity.bimodal` exist to be read. A bimodal abundance has two
  solutions, not one median.
- **Do not turn a limit into a point** in a table or a figure.
- State which model a number depends on when it matters (star-formation history family, the SFR
  calibration, the abundance calibration).

## Rules when changing code

- **Stage contract.** A stage reads upstream products through `ctx.require(stage, key)`, writes
  only `ctx.product(key)` files declared in `layout.PRODUCTS`, seeds every random draw from the
  configuration, and returns a small JSON-able summary.
- **Hashes.** A stage is rerun when the hash of its configuration sections changes. Adding a key
  to a hashed section makes every existing target stale. Put new keys in their own section and
  hash them only when they differ from the default (`registry.config_keys` shows the pattern).
- **Never change a default silently.** Defaults are science choices; changing one changes results.
- **Two interpreters.** The modules listed in `docs/development.md` must stay compatible with
  Python 3.7.
- **Optional modules.** Reach modules that may be absent through `markhor.optional`, never with a
  bare import in core code.
- **No writes outside the run directory**, and none under a `read_only_roots` path.
- **Tests.** Add a test with every change; tests use small synthetic data and need no downloads.
  Run `pytest -q` before saying something works.
- **Plots** must not change matplotlib's global settings at import time.

## Where to look

- A stage failed: `<run dir>/<stage>/stage.log` and the `error` field of its `manifest.json`.
- What an option does: its comment in `markhor/defaults.yaml`.
- What a file contains: `docs/outputs.md`.
- Step-by-step guides an agent can load: `skills/`.
