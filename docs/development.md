# Development

## Layout

```
markhor/
  cli.py            the command line: run, status, stages, show, batch, demo
  runner.py         runs the stages of one target in order, each as a subprocess
  registry.py       the stage list: order, dependencies, which config sections each stage depends on
  stage.py          entry point of one stage; writes its manifest
  config.py         target files and settings: merging, validation, path resolution
  layout.py         every product file of every stage (PRODUCTS)
  manifest.py       fingerprints and the freshness test
  context.py        what a stage receives: config, paths, cosmology, logger
  optional.py       access to modules that are not in every distribution
  stages/<name>.py  one file per stage, each defining run(ctx)
  astrometry.py photometry.py phottable.py extract.py slitspec.py    measurement code behind the stages
  linefit/          the line model, the emcee fit, its outputs and plots
  sed/              bagpipes data preparation, posterior reductions, calibration, line scaling
  sfr.py ism.py     star-formation rate; metallicity and classifications
  plots/            the summary figure and its panels
  batch.py          many targets at once
  demo.py           the synthetic galaxy
  priorcheck.py     data-set or prior-set?
  defaults.yaml     every configuration key with its default
filters/            filter curves
tests/              pytest
tutorials/          notebooks
```

## Tests

```bash
pytest -q                 # everything, about a minute
pytest -q tests/test_linefit.py
```

Tests that need bagpipes are skipped where it is not installed. The tests build their own small
synthetic data; none needs a download.

## The stage contract

A stage is `markhor/stages/<name>.py` with one function:

```python
def run(ctx):
    ...
    return {"some": "summary"}     # small and JSON-able; stored in the stage's manifest
```

- **Read** upstream products only through `ctx.require(stage, key)`, which raises a clear error
  when the product is missing, and inputs through `ctx.cfg`.
- **Write** only to `ctx.product(key)`. Every file is declared in `layout.PRODUCTS`, so nothing is
  written outside the target's run directory, and never under a `read_only_roots` path.
- **Register** the stage in `registry.py` with its dependencies and the configuration sections it
  depends on. Those sections are hashed to decide freshness, so list every section the stage
  reads and no more.
- **Seed** every random draw from the configuration, so a rerun reproduces the products.
- **Plots** set their style inside the plotting function (`with plt.rc_context(...)`), never at
  import time. PDF products are not inputs of later stages.

## Adding a configuration key

Add it to `defaults.yaml` with a comment. Unknown keys are rejected, so the key must exist there.

A new key inside a section that a stage hashes changes that stage's hash for every existing target,
and they all become stale. To avoid that, either give the key its own top-level section and hash it
only when it differs from its default (see `photometry_source` and `muse_calib` in
`registry.config_keys`), or accept the rerun.

## Python versions

The stages can run under two interpreters, and an older bagpipes environment may be Python 3.7. The
modules both environments import are kept compatible with it: `config`, `layout`, `manifest`,
`cosmo`, `filters`, `lines`, `registry`, `context`, `stage`, `optional`, `priorcheck` and `sed/`.
In those, avoid the walrus operator, `list[int]`-style annotations, and newer standard-library
functions.

## Modules outside this package

Some options call modules that are not part of this distribution. The core reaches them through
`markhor.optional`:

```python
from markhor import optional
imgfwd = optional.require("markhor.imgfwd", "photometry.method: fwdmodel")
```

`require` raises `NotInDistribution` with the option's name when the module is absent, and only
when the option is used. `optional.available(name)` tests for a module; the stage list uses it,
so a stage whose module is absent is simply not listed.

## bagpipes internals

`markhor/sed/` relies on a few bagpipes internals, which is why bagpipes is pinned to 1.3.5:

- `bagpipes.utils.working_dir` (bagpipes writes its `pipes/` tree relative to it);
- `bagpipes.fitting.fit.pmn` and `Sampler` (to pass a seed to the sampler);
- `filter_set.get_photometry` (kept one-dimensional for a single band);
- `model_galaxy.update` (emission lines added to the model with `bagpipes.lines_in_sed`);
- `posterior.get_advanced_quantities`, `posterior.samples`, `posterior.predict`.

Moving to a newer bagpipes means checking each of these.
