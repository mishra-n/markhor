# Outputs

Everything a target produces is under `<output_root>/<target name>/`, one folder per stage:

```
runs/mygalaxy/
  astrometry/    offsets.json  sources.csv  offsets.pdf
  photometry/    phot_raw.csv  phot_diagnostic.pdf
  spectrum/      spectrum_1d.fits  contamination.pdf  contamination_masks.pdf  (noise.npz)  (slit_spectrum.pdf)
  linefit/       chain.npz  ews.csv  linefit_summary.json  linefit.pdf  corner.pdf
  phot_correct/  phot_bagpipes.csv  peg_check.json
  sed_fit/       fit_settings.json  pipes/posterior/mygalaxy.h5  sed_fit.pdf
  sed_products/  sed_summary.json  sed_posteriors.npz  sed_panel.npz  calib_samples.npz  stellar_absorption.npz  (slit_calib.pdf)
  calib_lines/   line_fluxes.csv  line_posteriors.npz
  sfr/           sfr.json  sfr_draws.npz
  ism/           ism.json  ism_draws.npz  ism_diagnostics.pdf
  figure/        mygalaxy_summary.pdf
```

Every stage folder also has:

- **`manifest.json`**: the status (`ok`, `failed`, `n/a`), the configuration sections the stage
  used, a fingerprint of every input, the outputs, the run time, and a short `summary` of the
  result. This is what decides whether the stage is fresh.
- **`stage.log`**: what the stage printed.

Files in brackets are written only in some cases: `noise.npz` when a cube spectrum's errors come
from empty apertures, `slit_spectrum.pdf` and `slit_calib.pdf` for a 1-D spectrum. A stage that does
not apply to a target (for example `astrometry` for a photometry table) has only a manifest, with
status `n/a`.

Manifests and `fit_settings.json` record the machine's name, the Python interpreter and absolute
paths, so that a result can be traced. Keep that in mind before you share a run directory.

Small text files (`.json`, `.csv`) hold the results you will usually read. The `.npz` and `.h5`
files hold the full sample arrays behind them.

Percentile summaries are `{"p16": .., "p50": .., "p84": ..}`. Wavelengths are in Angstrom,
line fluxes in erg/s/cm², band fluxes in microjansky, magnitudes AB.

## astrometry

`offsets.json`

```json
{"reference": "r", "detect_band": "r",
 "offsets": {"<band>": {"dra_arcsec": .., "ddec_arcsec": .., "dra_err": .., "ddec_err": ..,
                        "n_sources": .., "source": "measured | override | reference"}},
 "muse": null}
```

`dra_arcsec` is ΔRA·cos δ. The offset is band minus reference: the true position of a source is its
WCS position minus the offset. `muse` has the same fields when the cube was measured.

`sources.csv` lists every detected source with its centroid in each band and whether it was used.

## photometry

`phot_raw.csv`, one row per band:

| Column | Meaning |
|---|---|
| `band`, `label`, `image` | the band and its image (empty for a table) |
| `segment_id`, `npix`, `bkg_per_pix` | the segment summed and the sky level |
| `flux`, `flux_err` | count rate |
| `mag_ab`, `mag_ab_err` | AB magnitude; empty when the flux is ≤ 0 |
| `fnu_ujy`, `fnu_ujy_err` | signed flux in μJy, defined for any flux |
| `a_lambda`, `a_lambda_source` | Galactic extinction and where it came from |
| `mag_ab_dered`, `fnu_dered_ujy`, `fnu_dered_ujy_err` | corrected for Galactic extinction |
| `dra_arcsec`, `ddec_arcsec` | the WCS offset applied |
| `method` | `segment`, or `table` for a photometry table |
| `note` | free text |

The remaining columns (`qso_*`, `ea_*`, `fwd_*`, `seg_fnu_ujy`) belong to options that are off by
default and are empty.

## spectrum

`spectrum_1d.fits`, a binary table in the extension `SPECTRUM`:

| Column | Meaning |
|---|---|
| `WAVE` | Å, in the medium given by the header keyword `AIRORVAC` |
| `FLUX`, `ERR` | erg/s/cm²/Å; `ERR` = 0 marks a pixel that is not used |
| `ERR_MUSE`, `ERR_BG`, `BKG`, `NOISEFAC` | cube spectra: the propagated error, the background's error, the subtracted background, the empirical noise factor |
| `ERR_PIPE`, `SKY`, `MASKBITS` | 1-D spectra: the input error, the sky, why a pixel is masked |

Header keywords record how it was made, for example `SPECSRC` (`slit` for a 1-D spectrum),
`FLUXCAL` (`relative` or `absolute`), `LSF` (the line-spread function the line fit uses),
`ERRMETH`, `NGALPIX` and `Z`.

`noise.npz` (cube spectra whose errors came from empty apertures) holds the noise factor against
wavelength.

## linefit

`ews.csv`, one row per line:

| Column | Meaning |
|---|---|
| `line`, `wave_rest_vac`, `wave_obs` | the line and where it is |
| `flux`, `flux_err_lo`, `flux_err_hi` | flux on the spectrum's own scale (before calibration) |
| `ew_obs`, `ew_obs_err_lo`, `ew_obs_err_hi` | observed-frame equivalent width, Å |
| `snr` | median over half the 16–84% range |
| `tied_to` | the line this one's flux is tied to, if any |

`linefit_summary.json`: the lines fitted and those dropped with the reason, `sigma_v`, `dz` and
`z_lines` as percentiles, the best fit's χ², and the MCMC diagnostics (`mcmc.acceptance_fraction`,
`mcmc.autocorr_time`).

`chain.npz`: `samples` (n, n_par) with their `labels`; `lines`; `line_flux` (n, n_line);
`sigma_v` and `dz` (n,); and what is needed to rebuild the model:
`markhor.linefit.model.evaluate(chain, wave)` returns the model and its continuum.

## phot_correct

`phot_bagpipes.csv`: the columns of `phot_raw.csv` plus, per band,

| Column | Meaning |
|---|---|
| `ew_in_band`, `emline_corr`, `emline_corr_err` | the line emission in the band, as an equivalent width and as a magnitude correction |
| `mag_ab_corr`, `fnu_corr_ujy` | with the line emission removed |
| `mag_final`, `fnu_final_ujy` (and `_err`) | what bagpipes fits |

## sed_fit

- `pipes/posterior/<name>.h5`: the bagpipes posterior (`samples2d`, `lnlike`, `lnz`).
- `fit_settings.json`: everything the fit used: bands and filter curves, the photometry columns,
  the spectrum and its fitted range, masks, `n_live`, `seed`, `sampler`, and `fit_instructions`
  exactly as passed to bagpipes (the model and its prior ranges).
- `sed_fit.pdf`: data against the best model, the calibration, and the 1-D marginals.

## sed_products

`sed_summary.json`

```json
{"n_samples": .., "logmstar": pct, "logsfr": pct, "ssfr": pct, "av": pct, "age_gyr": pct,
 "tau_gyr": pct, "metallicity": pct, "l_bol": pct, "sfr_timescale_myr": 100,
 "best_index": .., "best_criterion": "min chisq_phot", "sfh_component": "exponential"}
```

`logmstar` is the living stellar mass in solar masses; `logsfr` the star-formation rate averaged
over `sfr_timescale_myr`.

`sed_posteriors.npz` has the same quantities per posterior sample, plus `params` (n, n_par) with
`param_names`: the fitted parameters themselves, for checking them against their priors
([priors.md](priors.md)).

`calib_samples.npz`: the calibration polynomial per sample. `sed_panel.npz`: the arrays of the
SED panel. `stellar_absorption.npz`: per sample, the flux each emission line loses to the
stellar absorption under it.

## calib_lines

`line_fluxes.csv`, one row per line:

| Column | Meaning |
|---|---|
| `line`, `wave_obs`, `wave_obs_vac` | the line |
| `flux_p16`, `flux_p50`, `flux_p84` | calibrated flux, with stellar Balmer absorption added back |
| `loglum_p16`, `loglum_p50`, `loglum_p84` | log luminosity |
| `snr` | signal to noise of the calibrated flux |
| `calib_p16`, `calib_p50`, `calib_p84` | the calibration factor applied |
| `flux_raw_p16`, `flux_raw_p50`, `flux_raw_p84` | before calibration |
| `absorption_p50`, `ew_abs_rest_p50` | the absorption correction, as a flux and as a rest-frame EW |
| `tied_to`, `calib_extrapolated` | bookkeeping; `calib_extrapolated` is true for a line outside the fitted spectrum range |

`line_posteriors.npz` has the per-draw fluxes (`flux`, n × n_line) that `sfr` and `ism` use.

## sfr

`sfr.json`, the main keys:

| Key | Meaning |
|---|---|
| `recipe`, `line` | the Balmer line used |
| `logsfr_line` | log SFR from the line, as percentiles; `null` when it is a limit |
| `logsfr_line_kind` | `value`, or the kind of limit |
| `logsfr_line_limit` | the limit, when there is one |
| `dust.method` | `balmer`, `sed` or `none` |
| `dust.av_gas` | A_V of the gas, as percentiles |
| `reddening` | the Hα/Hβ ratio, E(B−V), A_V and a `flag` (`ok`, `low_snr`, `unphysical`) |
| `logsfr_sed`, `logmstar` | from the SED fit, for comparison |
| `main_sequence` | the relation used and the galaxy's offset from it (`delta_ms`) |

`sfr_draws.npz` holds the per-draw values.

## ism

`ism.json`, the main keys:

| Key | Meaning |
|---|---|
| `lines` | per line and doublet sum: `snr`, `detected`, observed and dust-corrected fluxes, and a `limit` when undetected |
| `indices` | R2, R3, N2, S2, R23, O32, O3N2, …: each with a `kind` (`measured`, `upper`, `lower`, `unconstrained`, `unavailable`) and percentiles |
| `metallicity.oh12` | 12 + log(O/H) as percentiles |
| `metallicity.indices_used`, `limits_used` | what went into it |
| `metallicity.bimodal`, `branches` | two solutions, when the posterior has two peaks |
| `metallicity.in_calibration_range`, `flags` | warnings to read before quoting the value |
| `metallicity.pp04_n2`, `pp04_o3n2` | Pettini & Pagel (2004) values for comparison |
| `classification` | per diagram (`nii_bpt`, `sii_bpt`, `oi_bpt`, `mex`, `blue`): the fraction of draws in each class and the most likely class |
| `dust` | the dust correction applied to the lines |

`ism_draws.npz` holds the per-draw abundance, index values and classes.
`ism_diagnostics.pdf` shows the diagrams and the abundance posterior.

## figure

`<name>_summary.pdf`: the one-page summary.

## Reading results in Python

```python
import json, numpy as np, pandas as pd
run = "runs/mygalaxy"
sed = json.load(open(f"{run}/sed_products/sed_summary.json"))
print(sed["logmstar"])                                  # {'p16': .., 'p50': .., 'p84': ..}
lines = pd.read_csv(f"{run}/calib_lines/line_fluxes.csv")
post = np.load(f"{run}/sed_products/sed_posteriors.npz")
print(post["param_names"], post["params"].shape)
```
