# Changelog

markhor follows semantic versioning in spirit: while the version is 0.x, interfaces can change
between minor versions. Changes that break existing target files or scripts are listed under
"Changed".

## 0.1.0 (unreleased)

First public release preparation.

### Added

- The pipeline: astrometry, photometry, spectrum extraction, emission-line fit, bagpipes SED fit,
  calibrated line fluxes, line star-formation rate, gas-phase metallicity and classifications,
  summary figure. Stages are rerun only when their configuration or inputs change.
- Two input routes: images + segmentation map + IFU cube, and a photometry table + a 1-D spectrum
  (`photometry_source: table`, `slit.format: table`). Photometry-only targets are supported.
- `markhor batch run` / `batch status` for many targets.
- `markhor demo`: a synthetic galaxy with known answers in both input forms, and
  `markhor demo --compare` to put recovered values next to them.
- `markhor.priorcheck`: labels a fitted parameter as measured, a limit, or set by its prior.
- Installs with `pip install -e .`; runs with one Python environment and no settings file, or with
  bagpipes in a separate environment.
- Options that need modules outside this distribution (forward-modelled photometry, quasar-light
  subtraction, survey catalogues, the environment panel) give a clear error when requested.
