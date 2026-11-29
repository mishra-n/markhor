# Installation

markhor runs on Linux and macOS (not Windows) with Python 3.9 or later.

It is installed from a clone in editable mode. The filter curves in `filters/` and the examples are
read from the clone, so keep it where you install it from.

## One environment (recommended)

```bash
git clone https://github.com/mishra-n/markhor.git
cd markhor
conda env create -f environment.yml
conda activate markhor
pip install -e .
markhor stages          # lists the eleven stages
```

`environment.yml` installs Python 3.11, numpy, scipy, astropy, matplotlib, pandas, emcee,
photutils, bagpipes 1.3.5 and MultiNest with its Python wrapper.

If `conda env create` spends a long time on "Solving environment", your conda is old. Either use
`mamba env create -f environment.yml`, or create a small environment and let pip do the rest:

```bash
conda create -n markhor -c conda-forge python=3.11 multinest pip
conda activate markhor
pip install -e ".[bagpipes,multinest,notebooks,dev]"
```

## Without conda

```bash
python -m venv ~/envs/markhor && source ~/envs/markhor/bin/activate
pip install -e ".[bagpipes,notebooks,dev]"
```

This leaves out MultiNest, which pip cannot install. bagpipes then samples with nautilus, and the
`sed_fit` stage records which sampler ran. The two samplers do not reproduce each other's fit
digit for digit.

## What the extras are

| Extra | Adds | Needed for |
|---|---|---|
| `bagpipes` | bagpipes 1.3.5, nautilus, spectres, h5py | the `sed_fit` and `sed_products` stages |
| `multinest` | pymultinest (the MultiNest library itself comes from conda) | sampling with MultiNest |
| `ifu` | mpdaf | `spectrum.extraction: circle` only |
| `notebooks` | jupyterlab, nbconvert, ipykernel | the tutorials |
| `dev` | pytest | running the tests |

bagpipes is pinned to 1.3.5 because markhor wraps a few of its internals (the sampler seed, the
working directory, emission lines added to the model). Another version may work but is untested.

The summary figure uses LaTeX for its text when `latex` is on your PATH and matplotlib's own text
layout otherwise. Set `MARKHOR_USETEX=0` or `1` to choose.

## Settings

markhor needs no settings file. Without one, every stage runs under the Python that runs
`markhor`, and the output goes to `./runs` (or to the folder named in `$MARKHOR_OUTPUT_ROOT`).

To change that, copy `settings.example.yaml` to one of these places, searched in this order:

1. the path in `$MARKHOR_SETTINGS`
2. `settings.yaml` at the top of the clone
3. `~/.config/markhor/settings.yaml`

```yaml
output_root: /data/me/runs              # run directories: <output_root>/<target>/<stage>/
read_only_roots: [/data/me/raw]         # markhor refuses to write under these
batch:
  jobs: 4                               # default for `markhor batch run -j`
```

## bagpipes in its own environment

If bagpipes and MultiNest live in a separate environment, name both interpreters and markhor runs
each stage under the right one:

```yaml
envs:
  fitting: /path/to/envs/markhor/bin/python       # every stage but the two below
  bagpipes: /path/to/envs/bagpipes/bin/python     # sed_fit and sed_products
```

Stages run as subprocesses with the clone on `PYTHONPATH`, so the bagpipes environment does not
need markhor installed, only bagpipes, numpy, scipy, astropy, h5py, PyYAML and spectres. The
modules those two stages import are kept compatible with Python 3.7.

## Checking the installation

```bash
pytest -q                       # a few hundred tests, about a minute
markhor demo --out demo
markhor run demo/demo_table.yaml
markhor demo --compare demo
```

The last command prints the recovered values next to the ones the demo was built from.
