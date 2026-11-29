---
name: markhor-run
description: Set up and run the markhor galaxy pipeline on a user's data. Covers choosing the input route (images + segmentation map + IFU cube, or a photometry table + a 1-D spectrum, or photometry only), writing the target YAML file, checking it, running and resuming stages, running many galaxies with markhor batch, and reading status. Use it whenever someone wants to fit a galaxy with markhor, write or fix a target file, run or rerun stages, or asks why a stage is stale or skipped.
---

# Running markhor on a galaxy

markhor runs a fixed list of stages on one galaxy described by a YAML target file. Work in this
order. Do not skip the checks; a full run takes minutes.

## 1. Pick the route

| The user has | Route | Template |
|---|---|---|
| images, a segmentation map, an IFU cube | images + cube | `demo/demo_ifu.yaml` |
| band fluxes or magnitudes, and a 1-D spectrum | table + spectrum | `demo/demo_table.yaml` |
| photometry only | either photometry source with `spectrum_source: none` | see below |

Write both templates with `markhor demo --out demo` and copy the one that fits.
`docs/inputs.md` gives every file format.

## 2. Write the target file

Keep it to what differs from `markhor/defaults.yaml`. Always needed:

```yaml
target: {name: NAME, ra: DEG, dec: DEG, z: REDSHIFT}
paths: {data_dir: /abs/path/to/the/data}
bands: [...]
```

Ask the user for anything you cannot read from their files. Never guess:

- the redshift;
- each band's filter curve (`markhor:filters/<file>` or their own two-column file) and its
  Galactic extinction `a_lambda`;
- for images: each image's calibration (`flux_method`, `mag_method`, `zp`);
- for a cube: whether its wavelengths are air or vacuum (`muse.wave_medium`);
- for a 1-D spectrum: air or vacuum (`slit.medium`), the line-spread function FWHM
  (`slit.lsf_fwhm`), and whether the flux scale is trusted (`slit.flux`).

Table route essentials:

```yaml
photometry_source: table
phot_table: {file: phot.csv}          # band, fnu_ujy, fnu_ujy_err (or mag_ab, mag_ab_err), a_lambda
spectrum_source: slit
slit: {file: spec.fits, format: table, medium: vacuum, flux: relative, lsf_fwhm: 3.0, lsf_floor: 1.0}
bagpipes: {photometry: flux, use_spectrum: false}
```

Photometry only: `spectrum_source: none` and `bagpipes: {use_spectrum: false}`.

Small cube with one source: `astrometry: {include_muse: false, region: all}`.

## 3. Check before running

```bash
markhor show TARGET.yaml        # loads and validates; prints the merged configuration
markhor run TARGET.yaml --dry-run
```

Fix every error first. Unknown keys are errors and the message names the key.

## 4. Run

```bash
markhor run TARGET.yaml                      # all stages; fresh ones are skipped
markhor run TARGET.yaml --until linefit      # stop after a stage
markhor run TARGET.yaml --from sfr           # rerun a stage and everything after it
markhor run TARGET.yaml --stages figure      # one stage
markhor status TARGET.yaml
```

- Expect minutes: the line fit is an MCMC, the SED fit a nested-sampling run. Start long runs in
  the background and read `<output_root>/<name>/<stage>/stage.log`.
- Do not add `--force` by default. A stage reruns by itself when its configuration or inputs
  change. Use `--from STAGE` after a code change.
- `n/a` is not a failure: it means the stage does not apply (no images, or no spectrum).

## 5. Many galaxies

```bash
markhor batch run targets/ -j 4 --dry-run
markhor batch run targets/ -j 4
markhor batch status targets/
```

Each target uses one thread; choose `-j` to match the cores available.

## 6. Hand over

Report where the run directory is, which stages ran, and anything the logs warned about. For the
numbers themselves use the `markhor-products` skill: every value needs its kind (measured, limit,
or not measured) before it is quoted.
