---
name: markhor-products
description: Read and report the results of a finished markhor run - stellar mass, SED parameters, emission-line fluxes, star-formation rate, dust, gas-phase metallicity, BPT class - with each value labelled as measured, an upper or lower limit, or not measured (set by its prior). Use it whenever someone asks what markhor found for a galaxy, wants a results table or summary, wants to plot or compare markhor outputs, or asks whether a fitted value can be trusted.
---

# Reading and reporting markhor results

A fit returns a median and an interval for everything, including quantities the data do not
constrain. The job here is to report what was measured as measured, limits as limits, and to say
plainly what was not measured. Do this check before writing any number, not after being asked.

## Where the results are

`<output_root>/<target>/`, one folder per stage (`docs/outputs.md` has every column):

| Result | File | Read |
|---|---|---|
| stellar mass, SED SFR, A_V, age, τ, metallicity | `sed_products/sed_summary.json` | percentiles `p16/p50/p84` |
| the fitted SED parameters, per sample | `sed_products/sed_posteriors.npz` | `params`, `param_names` |
| the SED model and prior ranges | `sed_fit/fit_settings.json` | `fit_instructions` |
| line fluxes | `calib_lines/line_fluxes.csv` | `flux_p16/p50/p84`, `snr` |
| line SFR and dust | `sfr/sfr.json` | `logsfr_line`, `logsfr_line_kind`, `dust`, `reddening` |
| abundance, indices, classes | `ism/ism.json` | `metallicity`, `indices`, `classification` |
| what ran and how | `<stage>/manifest.json` | `status`, `summary` |

First check every stage's `status` (`markhor status TARGET.yaml`). Do not report from a stage
that failed or is stale.

## Give every number a kind

| Kind | Report as |
|---|---|
| measured | median +upper −lower (16–84%) |
| upper / lower | a limit (95th or 5th percentile), never a point |
| prior_shaped / unconstrained | "not measured"; name the prior range |

### SED parameters

```python
import json, numpy as np
from markhor import priorcheck
run = "RUN_DIR"
post = np.load(f"{run}/sed_products/sed_posteriors.npz")
boxes = priorcheck.sed_parameters(json.load(open(f"{run}/sed_fit/fit_settings.json"))["fit_instructions"])
for j, name in enumerate(post["param_names"]):
    if name in boxes:
        lo, hi, log = boxes[name]
        r = priorcheck.classify(post["params"][:, j], lo, hi, log=log)
        print(name, r["kind"], priorcheck.quote(r), f"(width ratio {r['width_ratio']:.2f})")
```

- Report this table with the prior ranges next to it.
- With a few broad bands and no spectrum, expect the mass to be measured and age, τ, metallicity
  and A_V not to be. That is a correct result; say it.
- The stellar mass and SED SFR are derived from several parameters. The mass follows
  `massformed`. The SED SFR depends on age and τ: if those are not measured, neither is the SED
  SFR. Prefer the line SFR when there is one.

### Lines, SFR, abundance

- A line with `snr` below about 3 is not detected. Use `ism.json: lines.<line>.limit`.
- `sfr.json: logsfr_line_kind` other than `value` means the line SFR is a limit; the number is in
  `logsfr_line_limit`.
- `sfr.json: dust.method`: `none` means no dust correction, so the SFR is a lower limit on the
  corrected rate. `reddening.flag` other than `ok`: do not quote the reddening.
- `ism.json: indices.<name>.kind` says whether each index is measured or a limit.
- Before quoting `metallicity.oh12`, read `flags`, `in_calibration_range` and `bimodal`. If
  `bimodal` is true, report both `branches` with their weights, not the overall median.
- Classifications are fractions of draws per class. Report the fraction, not only the top class.

## Say what the numbers assume

One line is enough: the star-formation history family and IMF behind the mass, the Kennicutt &
Evans calibration behind the line SFR, the Curti et al. (2020) calibrations behind the abundance,
and, for a 1-D spectrum, that line fluxes are equivalent widths times the model continuum.

## Figures and tables

- Limits are drawn as arrows and written with < or >. Values that were not measured are left
  out, and the caption says how many.
- `figure/<name>_summary.pdf` is the pipeline's own one-page summary.
- `markhor demo --compare DIR` shows the whole pattern on the synthetic galaxy.

## A value the user wants to rely on

If a result matters and its kind is doubtful, test it: change the prior range in
`bagpipes.fit_instructions`, rerun with `markhor run TARGET.yaml --from sed_fit` into a separate
`output_root`, and see whether the value moves with the range. A measurement stays; a prior-set
value follows the range. Report the outcome either way.
