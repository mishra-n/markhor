<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/markhor_lockup_horizontal_dark_transparent.svg"><img alt="markhor" src="docs/markhor_lockup_horizontal_light_transparent.svg" width="420"></picture></p>

# markhor

A pipeline that takes one galaxy from data to physical properties: photometry, emission-line
fluxes, a stellar mass and star-formation history from a [bagpipes](https://bagpipes.readthedocs.io)
SED fit, a line-based star-formation rate, and a gas-phase metallicity.

## Status

Status: pre-release (0.x). Interfaces can change between versions.

## What it does

You describe a galaxy in a small YAML file, and `markhor run` works through a fixed list of stages.
Each stage writes its products and a record of what it used, and is rerun only when its inputs or
settings change.

| Stage | What it does | Main product |
|---|---|---|
| `astrometry` | measures each image's WCS offset from a reference band | `offsets.json` |
| `photometry` | sums the galaxy's segment in every band, or reads a table of fluxes | `phot_raw.csv` |
| `spectrum` | extracts the galaxy's spectrum from a cube, or reads a 1-D spectrum | `spectrum_1d.fits` |
| `linefit` | fits the emission lines with an MCMC | `chain.npz`, `ews.csv` |
| `phot_correct` | removes the line emission from the broadband fluxes | `phot_bagpipes.csv` |
| `sed_fit` | fits the photometry (and the cube spectrum) with bagpipes | the bagpipes posterior |
| `sed_products` | reduces the posterior: mass, SFR, dust, the spectrum's flux calibration | `sed_summary.json` |
| `calib_lines` | puts the line fluxes on the photometric flux scale | `line_fluxes.csv` |
| `sfr` | star-formation rate from a Balmer line, with a Balmer-decrement dust correction | `sfr.json` |
| `ism` | gas-phase oxygen abundance and BPT-style classifications | `ism.json` |
| `figure` | a one-page summary figure | `<name>_summary.pdf` |

There are two ways to give the data:

- **Images and a cube:** broadband images, a segmentation map and an IFU cube (the MUSE layout).
- **A table and a spectrum:** band fluxes or magnitudes in a CSV file and a 1-D spectrum.

A galaxy with photometry only also works; the line stages are then skipped.

Results come with their limits. A weak line gives an upper limit, not a value; a metallicity index
with a missing line is marked as a limit; and `markhor.priorcheck` tells you which fitted
parameters were set by the data and which by their prior. See [docs/priors.md](docs/priors.md).

## Installation

markhor is installed from a clone, so that the filter curves and examples stay with it.

```bash
git clone https://github.com/mishra-n/markhor.git
cd markhor
conda env create -f environment.yml     # Python, the scientific stack, bagpipes, MultiNest
conda activate markhor
pip install -e .
```

It runs on Linux and macOS. Without conda, `pip install -e ".[bagpipes]"` in any Python ≥ 3.9
environment works too; bagpipes then samples with nautilus instead of MultiNest.
[docs/installation.md](docs/installation.md) has the details, including how to keep bagpipes in a
separate environment.

## Quickstart

```bash
markhor demo --out demo                 # a synthetic galaxy with known answers
markhor run demo/demo_table.yaml        # photometry table + 1-D spectrum, about five minutes
markhor demo --compare demo             # recovered values next to the truth
```

The run directory `runs/demo_table/` then holds one folder per stage. `demo/demo_ifu.yaml` is the
same galaxy as images and a cube. Other commands:

```bash
markhor status demo/demo_table.yaml     # what has run, what is stale
markhor run demo/demo_table.yaml --from sfr       # rerun a stage and everything after it
markhor show demo/demo_table.yaml       # the full configuration, defaults included
markhor batch run targets/ -j 4         # many galaxies at once
```

[docs/quickstart.md](docs/quickstart.md) walks through the output.

## Tutorials

Executed notebooks in [tutorials/](tutorials/). Each takes a few minutes on one core once the two
demo runs exist (the cube route takes about half an hour, once):

1. [01_quickstart_synthetic](tutorials/01_quickstart_synthetic.ipynb): make the demo galaxy, run every stage, compare the results with the truth.
2. [02_table_and_spectrum](tutorials/02_table_and_spectrum.ipynb): your own photometry table and 1-D spectrum, and the usual mistakes.
3. [03_emission_lines](tutorials/03_emission_lines.ipynb): the line fit, equivalent widths, flux calibration, SFR and dust, metallicity, and what becomes a limit when the data are faint.
4. [04_sed_fit](tutorials/04_sed_fit.ipynb): the bagpipes model and its priors, what the data did and did not measure, and the rerun with wider priors.
5. [05_products_and_figures](tutorials/05_products_and_figures.ipynb): every product file, the summary figure, reruns, a small batch.
6. [06_real_galaxy](tutorials/06_real_galaxy.ipynb): a public SDSS galaxy from start to finish.

## Documentation

- [Installation](docs/installation.md)
- [Quickstart](docs/quickstart.md): the demo galaxy from start to finish
- [Inputs](docs/inputs.md): the two input routes and their file formats
- [Configuration](docs/configuration.md): target files, settings, every option
- [Stages](docs/stages.md): what each stage does and assumes
- [Outputs](docs/outputs.md): every product file and its columns
- [Limits and priors](docs/priors.md): what was measured, what is a limit, what may be quoted
- [Batch runs](docs/batch.md): running many galaxies
- [Development](docs/development.md): tests, code layout, adding a stage

## Using it with Claude or other agents

The repository carries files that help an AI coding agent use markhor well:
[AGENTS.md](AGENTS.md) (repository map, commands and the conventions an agent must follow;
[CLAUDE.md](CLAUDE.md) imports it for Claude Code) and three skills in [skills/](skills/),
`markhor-run` (setting up a target, running and resuming stages), `markhor-products` (reading and
reporting the results) and `markhor-debug` (a run that failed or looks wrong). To make the skills
available in every Claude Code session, copy or symlink them into your skills directory:

```bash
mkdir -p ~/.claude/skills
ln -s "$PWD/skills/markhor-run" "$PWD/skills/markhor-products" "$PWD/skills/markhor-debug" ~/.claude/skills/
```

Everything in markhor works the same without an agent: the documentation, the tutorials and
the command line are complete on their own.

## Citation

If you use markhor, please cite Mishra et al. (2026, in prep.):

- Mishra, N., et al. 2026, in prep.

Citation metadata is in [CITATION.cff](CITATION.cff).

markhor builds on bagpipes (Carnall et al. 2018), emcee (Foreman-Mackey et al. 2013) and astropy;
please cite them too.

## Related

[tahr](https://github.com/mishra-n/tahr) fits absorption lines in quasar spectra; markhor fits the
galaxies around those sightlines.

## License

No license has been chosen yet, so all rights are reserved for now. Contact the author if you want
to use or adapt the code.
