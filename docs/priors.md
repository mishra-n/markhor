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
| `upper_prior`, `lower_prior` | a limit whose own value moves with the bound on its open side | no value |
| `prior_shaped` | closed on both sides, but the interval is most of the prior's | no value; name the prior |
| `unconstrained` | open on both sides | no value |

Use ± only for `measured`. In a figure, draw a limit as an arrow and leave out the kinds that have
no value.

## Lines, star-formation rate, metallicity

These stages record limits themselves.

- **Line fluxes.** Whether a line is detected is decided in `ism/ism.json`: `lines.<line>.detected`,
  with `snr` the signal-to-noise of the flux as measured. An undetected line has a `limit` there;
  use it, not the median. Do not judge a Balmer line by the `snr` column of
  `calib_lines/line_fluxes.csv`: those fluxes have the stellar absorption under the line added
  back, which can make an undetected line look significant.
- **Line SFR** (`sfr/sfr.json`). `logsfr_line_kind` is `value` when the recipe line is detected.
  Below S/N 2 the SFR is a 3σ upper limit (`logsfr_line_limit`) and `logsfr_line` is null.
- **Dust for the SFR.** `dust.method` is `balmer` when the Balmer decrement could be measured.
  When it is `none` no correction was made, and the SFR is a lower limit on the dust-corrected
  rate. `reddening.flag` is `low_snr` or `unphysical` when the decrement should not be trusted.
- **The gas A_V cannot be negative.** Draws whose decrement falls below the Case B ratio are set
  to zero (`dust.decrement.frac_floored`). When more than a few per cent of the draws sit at that
  floor, the A_V is an upper limit, and the dust-corrected SFR is then a range: from the rate
  with no dust to the 95% point of the corrected rate. `sfr.json` still reports a median for
  both; `priorcheck.line_sfr_check("runs/mygalaxy")` does the check and returns the A_V's kind
  and the range.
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
| age | flat in log on 0.0001 to 15 Gyr; bagpipes cuts it at the age of the universe at the galaxy's redshift |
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
from markhor import priorcheck

results, priors = priorcheck.sed_check("runs/mygalaxy")
print(priorcheck.format_table(results))
```

This prints, for every fitted parameter (the calibration and noise terms included), its kind, what
may be quoted, and what closes each side. A side is open when any of these holds:

- **Edge mass.** More than 5% of the posterior lies within an edge window of the bound (10% of
  the range, or the posterior's own 1σ width if that is narrower).
- **Edge density.** The posterior's density in that window is more than a quarter of its peak
  density: it has not fallen off by the time it reaches the bound.
- **Its own bound.** Dropping the samples in that window, which is the posterior as it would be
  with the bound one window tighter, moves the 5% or 95% point on that side by more than a
  quarter of the posterior's standard deviation.
- **Another parameter's bound.** Dropping the samples that sit at another parameter's bound moves
  this parameter's 5% or 95% point by more than a quarter of a standard deviation. The tail then
  exists only because the other parameter is pressed against its range. A typical case is an age
  whose old tail goes with τ at its upper bound.

A limit is checked once more: if tightening the open bound moves the limit itself, the limit is
the prior's too (`upper_prior`, `lower_prior`) and has no value to quote.

Two bounds are physical and are treated differently: A_V cannot be negative, and stars cannot be
older than the universe. A posterior that reaches such a bound gives a limit that may be quoted,
with the bound named. `sed_check` uses the bounds the fit really had (`priorcheck.sed_priors`).

When both sides are closed, the width ratio decides: a posterior wider than half its prior is
`prior_shaped`. For a prior that is flat in log (the age), the widths are also compared in the
value itself. A posterior that is narrow in log but as wide as the prior in the value would move
under a prior flat in the value, so its interval depends on that choice and is `prior_shaped` too.

`markhor demo --compare` prints these kinds for the demo galaxy next to the true values, which is
a good way to see what each one looks like.

### Derived quantities

The stellar mass and the SED star-formation rate are computed from several parameters, so they
have no prior range of their own. `sed_check` checks them against the other parameters' bounds
only (the third test above) and marks them `derived`. Read their values as "given the model and
its ranges":

- The **stellar mass** follows the mass formed, with a mass-to-light ratio that depends on age,
  τ and metallicity. When those are limits, the mass can still shift by several hundredths of a
  dex if their ranges change.
- The **SED star-formation rate** depends on age and τ. With photometry alone those are usually
  limits, and the SED SFR is then largely set by their ranges. Prefer the line SFR when there is
  one.

### The rerun check

The checks above are a screen. They look only at the samples of one fit, so they cannot see a
dependence on a bound the samples do not reach, and they cannot replace the direct test: refit
with the ranges widened (`bagpipes.fit_instructions`) and compare. A measurement stays put; a
prior-set value follows the range. Do this before a value goes into a paper, and quote a value
that moved with the range it assumes. Tutorial 04 does it for the demo galaxy.

### The calibration polynomial

When a cube spectrum is fitted, `bagpipes.calib` scales it to the photometry. Its zeroth-order
term has a wide prior range (`c0: [-3, 3]`). If the fitted value sits at the edge of that range,
the spectrum and the photometry disagree by more than the range allows, and the fit is not to be
trusted: look for an aperture mismatch, a background problem or a bad band before widening it.
`sed_products/calib_samples.npz` has the samples (`coefs`).

The noise term `noise:scaling` multiplies the spectrum's errors and cannot go below 1. A value
sitting at 1 means the errors needed no inflation. `sed_check` reports it as `upper_prior`, which
is expected there and not a problem with the fit.

## Results that depend on the model

A kind of `measured` says the data constrain the parameter within the model. It does not say the
model is right. The stellar mass assumes the star-formation history family and the initial mass
function; the line SFR assumes the Kennicutt & Evans calibration and Case B ratios; and a 1-D
spectrum's line fluxes assume the slit saw the same equivalent widths as the whole galaxy.

The abundance assumes the Curti et al. calibrations. Each index's scatter enters the fit, but the
indices are treated as independent, so with several of them the quoted interval can be a few
hundredths of a dex. That is smaller than the roughly 0.1 dex by which strong-line calibrations
differ from one another, which is the uncertainty to keep in mind when comparing with other work.
