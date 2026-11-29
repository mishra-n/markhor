# Stages

`markhor run target.yaml` runs these stages in order. `markhor stages` prints the list with each
stage's dependencies.

```
astrometry ─ photometry ─ phot_correct ─ sed_fit ─ sed_products ─┬─ calib_lines ─ sfr ─ ism ─┐
           └ spectrum ── linefit ──────────┘                     └───────────────────────────┴─ figure
```

A stage that does not apply to a target is reported as `n/a`: `astrometry` for a photometry
table, and the five spectrum stages (`spectrum`, `linefit`, `calib_lines`, `sfr`, `ism`) for a
target with no spectrum.

Conventions used throughout:

- Wavelengths are in Angstrom. Rest wavelengths of lines are vacuum. A cube spectrum stays in the
  cube's own medium (`muse.wave_medium`); a 1-D spectrum is converted to vacuum.
- Flux densities are in erg/s/cm²/Å, line fluxes in erg/s/cm², band fluxes in microjansky,
  magnitudes AB, luminosities in erg/s.
- Summaries give percentiles as `{"p16": .., "p50": .., "p84": ..}`.
- One cosmology per target (`cosmology`, default flat ΛCDM with H0 = 70, Ωm = 0.3, which is also
  what bagpipes uses internally).

## astrometry

Measures the offset of each band's WCS from a reference band (`astrometry.reference`, default the
first band). Sources are detected in one band, their centroids measured in every band, and each
band's offset is the clipped median of the per-source differences. The photometry and the figure
then place the segment and the stamps with the corrected WCS.

The error of an offset comes from the scatter of the per-source differences (`dra_err`,
`ddec_err`, with `n_sources`). With fewer than about ten sources that scatter is itself poorly
known and the error can come out far too small; judge such an offset by `n_sources` and by
`offsets.pdf`, not by its error.

With `astrometry.include_muse: true` (the default) the cube's white-light image is measured too.
That needs several sources inside the cube's footprint; for a small cube set
`include_muse: false` and `region: all`.

## photometry

**Images.** The galaxy's segment in the segmentation map is projected onto each image and summed.
The sky is the clipped median of the cutout's pixels outside every segment. The result is a count
rate, converted to an AB magnitude and a signed flux in microjansky with the band's calibration,
and corrected for Galactic extinction.

- A flux ≤ 0 has no magnitude but keeps its flux and error, so a non-detection still enters the
  fit (with `bagpipes.photometry: flux`).
- The default error is the sky scatter times √(number of pixels), which misses correlated noise.
  `photometry.empty_apertures` measures the error from copies of the segment placed on empty sky
  instead.
- The photometry is that of the segment. If the segment misses part of the galaxy's light, so
  does the flux.

**Table.** With `photometry_source: table` the fluxes are read from a CSV file and written in the
same form ([inputs.md](inputs.md)).

## spectrum

**Cube.** The segment is projected onto the cube and its spaxels summed at every wavelength. A
local background is subtracted: the mean of the valid spaxels within 3″ of the galaxy that lie
outside every segment (grown by 0.8″) and outside continuum sources. The error spectrum comes
from apertures of the same shape on empty parts of the cube; when the cube is too small for
enough of them, it is the propagated variance rescaled by the background's scatter.

**1-D spectrum.** With `spectrum_source: slit` the spectrum is read from a file, converted to
vacuum, masked (bad pixels, the telluric A and B bands for a relative spectrum, a trusted range),
and given a noise spectrum checked against the scatter of its line-free pixels.

## linefit

Fits the emission lines with emcee.

- **Which lines.** `lines.fit: auto` takes every candidate ([OII] 3727, 3729; [NeIII] 3869; Hδ,
  Hγ, Hβ; [OIII] 4960, 5008; [OI] 6302; [NII] 6549, 6585; Hα; [SII] 6718, 6732) that the
  spectrum covers and that is clear of the edges, sky lines and a notch.
- **Model.** Each line is a Gaussian whose width combines one velocity dispersion shared by all
  lines with the instrument's line-spread function, integrated over each pixel. Each group of
  nearby lines sits on its own straight-line continuum. One redshift offset is shared.
- **Fixed ratios.** [OIII] 5008/4960 = 2.98 and [NII] 6585/6549 = 2.96 are tied. The [OII] and
  [SII] doublet ratios are free within their physical ranges.
- **Output.** Flux samples for every line, their equivalent widths, and diagnostics
  (acceptance fraction, autocorrelation time, χ² of the best fit).

The line fit does not model stellar absorption under the Balmer lines. That is added back later
from the SED model (`calib_lines`).

## phot_correct

Removes line emission from the broadband fluxes, so that the SED fit sees stellar continuum. For
each band the correction is computed from the fitted lines' equivalent widths and the filter
curve. It also applies optional per-band calibration terms (`flux_scale_mag`, `zp_sys_mag`) and
writes the table bagpipes reads.

## sed_fit

Fits a bagpipes model to the corrected photometry, and to the cube spectrum when there is one.

- **Model.** `bagpipes.fit_instructions`; by default an exponentially declining star-formation
  history (age, τ, mass formed, metallicity) with Calzetti dust. The redshift is fixed at
  `target.z`.
- **Spectrum.** Pixels around emission lines and sky lines are masked. A low-order polynomial
  (`bagpipes.calib`) absorbs the difference between the spectrum's flux scale and the
  photometry's, and a noise-scaling term lets the fit inflate the spectrum's errors.
- **Sampler.** MultiNest through pymultinest, seeded (`bagpipes.seed`) so that a rerun gives the
  same answer. Without MultiNest, bagpipes' nautilus sampler.
- A 1-D spectrum is never fitted here: only its lines are used, scaled by the photometric fit
  ([inputs.md](inputs.md)).

## sed_products

Reduces the posterior to what later stages need: the stellar mass, SED star-formation rate
(averaged over 100 Myr), A_V, age, τ and metallicity with their percentiles; the per-sample
arrays; the calibration polynomial samples; the arrays behind the SED panel; and the stellar
absorption under each Balmer line.

## calib_lines

Puts the line fluxes on the photometric flux scale by combining draws from the line-fit chain
with draws from the calibration posterior, so the line flux errors include the calibration's.
Each Balmer line also gets the flux its stellar absorption hid (`calib_lines.balmer_absorption:
sed`).

For a 1-D spectrum the flux of a line is its equivalent width times the SED model's continuum at
the line.

## sfr

A star-formation rate from a Balmer line: Hα when fitted, else Hβ, Hγ or Hδ scaled by the Case B
ratios, with the Kennicutt & Evans (2012) calibration, log SFR = log L(Hα) − 41.27 (Kroupa IMF).

- **Dust.** From the Balmer decrement with the Calzetti curve when a second Balmer line is
  detected at S/N ≥ 3. Otherwise no correction is made and the SFR is a lower limit.
- **Limits.** A recipe line below S/N 2 gives a 3σ upper limit instead of a value.
- Also reports the offset from the star-forming main sequence (Boogaard et al. 2018 by default)
  at the fitted stellar mass.

`sfr.json` says which of these happened (`logsfr_line_kind`, `dust.method`).

## ism

A gas-phase oxygen abundance and ionisation classifications from the calibrated, dust-corrected
lines.

- **Metallicity.** The strong-line calibrations of Curti et al. (2020), combined over the
  independent indices available among R2, R3, N2 and S2, on a grid of 12 + log(O/H) from 7.0 to
  9.3 with a flat prior. A line below S/N 3 enters as an upper limit on its index. A posterior
  with two separated peaks is reported as two branches, not as one median.
- **Classifications.** The [NII], [SII] and [OI] BPT diagrams, the mass–excitation diagram and the
  blue diagram, each as the fraction of posterior draws in every class.
- Each index carries a `kind`: `measured`, `upper`, `lower`, `unconstrained` or `unavailable`.

## figure

One page: image stamps of every fitted band with the segment's position, the filter curves and the
SED with the model, the spectrum around up to five lines with the line model, and the galaxy on the
star-forming main sequence with its metallicity and reddening. A target with a photometry table has
no stamp row.
