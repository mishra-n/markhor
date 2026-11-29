---
name: markhor-debug
description: Diagnose a markhor run that failed, stalled, was skipped or gave a suspicious result. Covers reading stage logs and manifests, configuration errors, stale and n/a stages, a locked target, missing optional modules, astrometry with too few sources, line-fit and bagpipes problems, a missing LaTeX or MultiNest, and results pressed against a prior bound. Use it whenever a markhor command errors, a stage says FAILED or stale, a fit looks wrong, or the user asks why something did not run.
---

# Debugging a markhor run

Find the first stage that failed and read its log. Do not rerun everything with `--force`.

## 1. Locate the failure

```bash
markhor status TARGET.yaml
```

For each stage it prints status, when it finished and why it is or is not fresh. Then:

- `<output_root>/<name>/<stage>/stage.log`: what the stage printed, with the traceback.
- `<output_root>/<name>/<stage>/manifest.json`: `status`, `error`, the configuration it used.

Later stages that depend on a failed one are skipped, not broken. Fix the first failure.

## 2. Common causes

| Symptom | Cause | Fix |
|---|---|---|
| `unknown key ...` when loading | typo, or a key in the wrong section | compare with `markhor/defaults.yaml`; `markhor show` validates |
| `missing required key` | `target.name/ra/dec/z`, `paths.data_dir`, or the cube / segmentation map for the image route | add it; a table route needs no cube or map |
| stage is `n/a` | it does not apply: `astrometry` with a photometry table, the line stages with `spectrum_source: none` | nothing to fix |
| stage is `stale` | its configuration or an input file changed | `markhor run` reruns it |
| "stage code changed" | markhor was updated after the stage ran | rerun with `--from STAGE` if the change matters |
| `... is locked by another markhor run` | another run of the same target is active (`markhor status` says which) | wait for it; a run that was killed releases its lock by itself |
| `... needs markhor.X, which is not part of this distribution` | an option whose module is not installed | turn the option off (`docs/configuration.md`, last section) |
| `band 'x': ... needs a_lambda` | no Galactic extinction for the band | give `a_lambda` per band |
| astrometry: too few sources | few stars in common, or a small cube | `astrometry: {include_muse: false, region: all}`; or `compute: false` if the images are already aligned |
| `target position falls on segmentation background` | the coordinates are not on a segment | set `segmap.segment_id`, or `segmap.aperture_arcsec` |
| linefit: a line is "dropped" | it falls off the spectrum, on a sky line or in a masked range | expected; see `linefit_summary.json: dropped` |
| `spectrum_source 'slit' needs bagpipes.use_spectrum: false` | a 1-D spectrum is never fitted by bagpipes | set it |
| `unknown slit.instrument` | a 1-D spectrum without its line-spread function | set `slit.lsf_fwhm` |
| bagpipes: "PyMultiNest import failed" | MultiNest is not installed | fine: nautilus is used; or install it (`docs/installation.md`) |
| figure: LaTeX errors | a broken LaTeX | `MARKHOR_USETEX=0 markhor run TARGET.yaml --stages figure` |
| output in an unexpected place | no settings file, so `./runs` | `docs/installation.md`, Settings |

## 3. A fit that ran but looks wrong

- **Line fit.** Open `linefit/linefit.pdf`. In `linefit_summary.json` check the best fit's
  `chi2_dof` and `mcmc.acceptance_fraction` (healthy: roughly 0.2 to 0.5) and that `nsteps` is
  many times `autocorr_time`. A redshift offset at ±`lines.dz_bound` means `target.z` is off.
- **SED fit.** Open `sed_fit/sed_fit.pdf`. If MultiNest printed "converging towards the edge of
  the prior", find which parameter with `markhor.priorcheck` (the `markhor-products` skill).
  A calibration term at its bound (`sed_products/calib_samples.npz`, `coefs`) means the spectrum
  and the photometry disagree in flux: look for an aperture mismatch or a bad band before
  widening anything.
- **Photometry.** Open `photometry/phot_diagnostic.pdf`: is the segment on the galaxy in every
  band, and is the sky region clean?
- **Spectrum.** Open `spectrum/contamination.pdf` (cube) or `slit_spectrum.pdf` (1-D): are the
  lines where the markers are? If not, the redshift or the wavelength medium is wrong.

## 4. Rerun only what is needed

```bash
markhor run TARGET.yaml --from STAGE      # this stage and everything after it
markhor run TARGET.yaml --stages STAGE    # only this stage
```

To try a change without overwriting results, point a second settings file at another
`output_root` (`MARKHOR_SETTINGS=other.yaml markhor run ...`).

## 5. If it is a bug

Reproduce it on the synthetic galaxy (`markhor demo --out demo`), which needs no private data,
and run `pytest -q`. Report the command, the stage log and the markhor version
(`python -c "import markhor; print(markhor.__version__)"`).
