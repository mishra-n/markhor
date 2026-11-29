# Limits, priors, and what may be quoted

A fit always returns a median and an interval, even for a quantity the data say nothing about. In
that case the interval is the prior's, and quoting it as a measurement is wrong. markhor tries to
make the difference visible. This page says where to look.

## The kinds of result

| Kind | Meaning | How to quote it |
|---|---|---|
| `measured` | the data close the interval on both sides | median with its 16–84% range |
| `upper` | the low side is open | an upper limit |
| `lower` | the high side is open | a lower limit |
| `prior_shaped` | closed on both sides, but the interval is most of the prior's | no value; name the prior |
| `unconstrained` | the posterior is the prior | no value |

## Lines, star-formation rate, metallicity

These stages record limits themselves.

- **Line fluxes** (`calib_lines/line_fluxes.csv`). `snr` is the flux median over half its 16–84%
  range. Below about 3 a line is not detected; use its limit from `ism.json`
  (`lines.<line>.limit`), not its median.
- **Line SFR** (`sfr/sfr.json`). `logsfr_line_kind` is `value` when the recipe line is detected.
  Below S/N 2 the SFR is a 3σ upper limit (`logsfr_line_limit`) and `logsfr_line` is null.
- **Dust for the SFR.** `dust.method` is `balmer` when the Balmer decrement could be measured.
  When it is `none` no correction was made, and the SFR is a lower limit on the dust-corrected
  rate. `reddening.flag` is `low_snr` or `unphysical` when the decrement should not be trusted.
- **Metallicity indices** (`ism/ism.json`). Every index has a `kind`. An index with an undetected
  line is a limit and enters the abundance fit as one.
- **Abundance.** Read `metallicity.flags`, `in_calibration_range` and `bimodal` before quoting
  `oh12`. A bimodal posterior has two solutions (`branches`), and its overall median lies between
  them where there is little probability. The grid runs from 7.0 to 9.3 with a flat prior; an
  abundance pressed against either end is a limit.

## The SED fit

The SED parameters have flat priors over fixed ranges (`bagpipes.fit_instructions`):

| Parameter | Default prior |
|---|---|
| mass formed, log M☉ | flat on 2 to 13 |
| age | flat in log on 0.0001 to 15 Gyr |
| τ | flat on 0.01 to 5 Gyr |
| stellar metallicity | flat on 0.01 to 1.2 solar |
| A_V | flat on 0 to 2 mag |

How much of this the data pin down depends on the data. With a handful of optical bands and no
spectrum, the stellar mass is usually measured, while age, τ, metallicity and A_V mostly return
their priors: they trade off against each other, and broadband colours cannot separate them. A
spectrum helps with A_V and age. This is normal, but it means the percentiles of those parameters
in `sed_summary.json` are not measurements.

### Checking a fit

```python
import json, numpy as np
from markhor import priorcheck

run = "runs/mygalaxy"
post = np.load(f"{run}/sed_products/sed_posteriors.npz")
boxes = priorcheck.sed_parameters(json.load(open(f"{run}/sed_fit/fit_settings.json"))["fit_instructions"])
for j, name in enumerate(post["param_names"]):
    if name in boxes:
        lo, hi, log = boxes[name]
        res = priorcheck.classify(post["params"][:, j], lo, hi, log=log)
        print(f"{name:26} {res['kind']:14} {priorcheck.quote(res)}")
```

`classify` uses two numbers:

- **width ratio:** the posterior's 16–84% width over the prior's. Near 1, the posterior is the
  prior.
- **edge mass:** the share of the posterior within 10% of the range of each bound (or within the
  posterior's own 1σ width, if that is narrower). Above 5%, that side is open: the bound, not the
  data, stops the posterior there.

A side that is open at a physical bound (A_V cannot be negative) makes the result a limit all the
same.

`markhor demo --compare` prints this table for the demo galaxy next to the true values, which is
a good way to see what each kind looks like.

### Derived quantities

The stellar mass and the SED star-formation rate are computed from several parameters, so they
have no prior range of their own, and `priorcheck` does not classify them. As a guide:

- The **stellar mass** follows the mass formed. If `massformed` is `measured`, so is the mass,
  to within the mass-to-light uncertainty the other parameters carry.
- The **SED star-formation rate** depends on age and τ. If those are unconstrained, the SED SFR
  is largely set by their priors. Prefer the line SFR when there is one.

To be sure about a value that matters, refit with the prior ranges changed
(`bagpipes.fit_instructions`) and see whether the value moves with them. A measurement stays put;
a prior-set value follows the range.

### The calibration polynomial

When a cube spectrum is fitted, `bagpipes.calib` scales it to the photometry. Its zeroth-order
term has a wide prior range (`c0: [-3, 3]`). If the fitted value sits at the edge of that range,
the spectrum and the photometry disagree by more than the range allows, and the fit is not to be
trusted: look for an aperture mismatch, a background problem or a bad band before widening it.
`sed_products/calib_samples.npz` has the samples (`coefs`).

## Results that depend on the model

A kind of `measured` says the data constrain the parameter within the model. It does not say the
model is right. The stellar mass assumes the star-formation history family and the initial mass
function; the line SFR assumes the Kennicutt & Evans calibration and Case B ratios; the abundance
assumes the Curti et al. calibrations, whose own scatter (about 0.1 dex) is in the quoted
interval; and a 1-D spectrum's line fluxes assume the slit saw the same equivalent widths as the
whole galaxy.
