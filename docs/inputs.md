# Inputs

markhor works on one galaxy at a time. Each galaxy has a small YAML file, the *target file*, which
names its data. There are two ways to give the data:

| Route | You have | Set in the target file |
|---|---|---|
| Images and a cube | broadband images, a segmentation map, an IFU cube | nothing (this is the default) |
| Table and spectrum | band fluxes or magnitudes, and a 1-D spectrum | `photometry_source: table`, `spectrum_source: slit` |

A galaxy with photometry only (no spectrum) uses `spectrum_source: none` with either kind of
photometry. The line stages are then skipped and the SED fit uses the photometry alone.

`markhor demo --out demo` writes a working example of both routes; the two target files it writes
are good templates.

## What every target needs

```yaml
target:
  name: mygalaxy        # also the name of its output directory
  ra: 150.0             # degrees
  dec: 2.0
  z: 0.300              # the redshift every stage uses; the line fit may move it by |dz| < 0.002
paths:
  data_dir: /path/to/data    # relative paths below are read from here
bands:
  - ...                 # one entry per band, see each route
```

A path may be absolute, relative to `paths.data_dir`, or `markhor:<path>` for a file in your clone
of markhor (for example `markhor:filters/decam_g.txt`). `paths.data_dir` itself may be absolute or
relative to the folder that holds the target file.

## Filter curves

Each band needs a filter curve: a text file with two columns, wavelength in Angstrom and
throughput. The curves in `filters/` cover SDSS, DECam, HSC, MegaCam, VISTA, HST ACS F814W, WFC3/IR
F140W and F160W, and the Magellan IMACS and LDSS3 Sloan filters; `filters/README.md` gives the
source of each. Use your own file for any other band.

## Galactic extinction

markhor fits fluxes corrected for Galactic extinction, so each band needs its extinction in
magnitudes:

- **Images:** set `a_lambda` in each band entry and `reddening: {source: table}`.
- **Table:** give an `a_lambda` column, or `a_lambda` in each band entry, or say the table is
  already corrected with `phot_table: {dereddened: true}`.

## Route 1: images, a segmentation map and a cube

```yaml
muse:
  cube: cube.fits
  wave_medium: air          # air | vacuum: the cube's wavelength convention
segmap:
  file: seg.fits
reddening:
  source: table
bands:
  - key: g                  # your name for the band
    label: '$g$'            # shown on figures
    image: g.fits
    filter_curve: 'markhor:filters/decam_g.txt'
    flux_method: as_is      # as_is | dn_over_exptime | dn_gain_over_exptime
    mag_method: zeropoint   # zeropoint | header_zp | photflam
    zp: 30.0                # AB zero point, for mag_method: zeropoint
    a_lambda: 0.065
```

**Images.** One 2-D FITS image per band with a celestial WCS. `flux_method` says how the pixel
values become a count rate (`dn_over_exptime` divides by the header's `EXPTIME`,
`dn_gain_over_exptime` also multiplies by `GAIN`). `mag_method` says how a count rate becomes a
flux: an AB zero point you give (`zeropoint`), one in the header (`header_zp`), or HST's
`PHOTFLAM` and `PHOTPLAM` (`photflam`).

**Segmentation map.** An integer image (SExtractor's `SEGMENTATION` check image works) on any grid
with a WCS. The galaxy is the segment under its coordinates, or `segmap.segment_id`. Its pixels
are the photometric footprint in every band and the extraction footprint in the cube. For a
galaxy the map does not hold, `segmap.aperture_arcsec` makes a circular segment instead.

**Cube.** A FITS cube with a `DATA` extension and a variance extension `STAT` (the MUSE
layout), a spectral axis in Angstrom, and a `BUNIT` keyword giving the flux unit (for MUSE,
10⁻²⁰ erg/s/cm²/Å). `muse.lsf` is the line-spread function; the default is the MUSE one.
`muse.notch: [lo, hi]` blanks a wavelength range (an AO notch filter).

**Astrometry.** The first stage measures the offset of each band's WCS from a reference band,
using the sources the images share, and the photometry then places the segment correctly in every
band. It also measures the cube against the images when the cube holds enough sources; for a
small cube set `astrometry: {include_muse: false, region: all}`.

## Route 2: a photometry table and a 1-D spectrum

```yaml
photometry_source: table
phot_table:
  file: phot.csv
bands:
  - {key: g, label: '$g$', filter_curve: 'markhor:filters/decam_g.txt'}
  - {key: r, label: '$r$', filter_curve: 'markhor:filters/decam_r.txt'}
spectrum_source: slit
slit:
  file: spec1d.fits
  format: table
  medium: vacuum          # vacuum | air: the spectrum's wavelength convention
  flux: relative          # relative | absolute
  lsf_fwhm: 3.0           # line-spread function FWHM in Angstrom
  lsf_floor: 1.0
bagpipes:
  photometry: flux
  use_spectrum: false     # required with a 1-D spectrum
```

### The photometry table

A CSV file with a header line and one row per band. Lines starting with `#` are comments.

| Column | Needed | Meaning |
|---|---|---|
| `band` | yes | the band's `key` in the target file |
| `fnu_ujy`, `fnu_ujy_err` | this pair or the next | total flux density and its 1σ error, in microjansky. Negative fluxes are fine. |
| `mag_ab`, `mag_ab_err` | | AB magnitude and its error |
| `a_lambda` | no | Galactic extinction of the band, in magnitudes |
| `note` | no | free text |

```csv
band,fnu_ujy,fnu_ujy_err,a_lambda
g,1.74,0.05,0.065
r,3.86,0.12,0.043
```

When a row has both pairs the flux is used. Give a non-detection as its measured flux and error,
not as a limit: the fit uses signed fluxes (`bagpipes: {photometry: flux}`). Rows for bands the
target file does not list are skipped; a listed band with no row is an error.

The fluxes should be total fluxes of the galaxy, since the SED fit turns them into a stellar mass.

### The 1-D spectrum

`slit.format: table` reads either

- a FITS file whose first table extension has the columns below, or
- a text file whose first line names the columns, separated by spaces or commas.

| Column | Names accepted (any case) |
|---|---|
| wavelength in Angstrom, increasing | `wave`, `wavelength`, `lambda`, `lam`; or `loglam` (log10 of it) |
| flux | `flux` |
| 1σ error | `err`, `error`, `sigma`, `flux_err`, `ferr`; or `ivar` (inverse variance; ≤ 0 means "ignore this pixel") |
| good-pixel mask, optional | `mask` (1 = good) |
| sky spectrum, optional | `sky` |

A spectrum from SDSS (`loglam`, `flux`, `ivar`) can be read as it is.

Settings that matter:

- **`slit.medium`** is the wavelength convention of the file. Results are in vacuum.
- **`slit.lsf_fwhm`** is the instrument's line-spread function, FWHM in Angstrom. Always give it.
  If the file has a `sky` column with at least four clean sky lines, the width measured from them
  is used instead, and `lsf_fwhm` is only the fallback; leave the column out to use your number.
- **`slit.lsf_floor`** (default 0.6) lets the line fit use an LSF down to that fraction of the
  nominal one, because a compact source in a wide slit has narrower lines than the sky. Set 1.0
  for a fibre or whenever the LSF is known, as the example above does.
- **`slit.flux: relative`** (the default) means the flux scale is not trusted.
- **`slit.telluric: mask`** (the default) gives the telluric A and B bands no weight in a
  relative spectrum. If a line you need falls there and the spectrum is already corrected for
  telluric absorption, set `none`.
- **`slit.heliocentric: auto`** (the default) shifts the wavelengths to the heliocentric frame
  when the file's header gives the observing date and the site (`DATE-OBS`, `SITELONG`,
  `SITELAT`). Set `none` for a spectrum that is already heliocentric, as survey spectra are.
- **`slit.trusted_range: [lo, hi]`** limits the wavelengths used; by default the whole spectrum.

### How a 1-D spectrum gets its flux scale

A slit or fibre takes in only part of a galaxy's light, so markhor does not fit the 1-D spectrum's
continuum. It measures each line's equivalent width on the spectrum and multiplies it by the
continuum of the SED model fitted to the photometry. Two consequences:

- The spectrum's absolute scale and any smooth tilt in its response drop out.
- The result assumes the line equivalent widths in the slit are those of the whole galaxy.

A spectrum with no detected continuum has no equivalent widths. Its lines then keep their relative
fluxes (ratios, metallicity and BPT class still work) but there is no line flux scale and no
line-based star-formation rate.

## Photometry only

```yaml
spectrum_source: none
bagpipes:
  use_spectrum: false
```

The spectrum, line-fit, line-calibration, SFR and metallicity stages are reported as `n/a`. The
SED fit gives the stellar mass and an SED-based star-formation rate.
