# Quickstart

This page runs markhor on a made-up galaxy whose true properties are known, so you can see every
stage work and check the answers. It needs no data of your own and no settings file. Install
markhor first ([installation.md](installation.md)).

## 1. Make the demo galaxy

```bash
markhor demo --out demo
```

This writes a folder `demo/` with:

| File | What |
|---|---|
| `data/phot.csv` | fluxes in four bands (g, r, i, z) |
| `data/spec1d.fits` | a 1-D spectrum with emission lines |
| `data/g.fits` … `z.fits`, `data/seg.fits`, `data/cube.fits` | the same galaxy as images, a segmentation map and an IFU cube |
| `demo_table.yaml` | target file for the table + spectrum route |
| `demo_ifu.yaml` | target file for the images + cube route |
| `truth.json` | the values that went in |

The galaxy sits at redshift 0.3. Its stars follow one of the model families bagpipes fits (an
exponentially declining star-formation history with dust), and its emission lines follow from its
star-formation rate, dust and oxygen abundance. The data carry noise and two deliberate flaws that
the pipeline has to handle: the 1-D spectrum holds only about half of the galaxy's light, and the
cube's flux scale is 10% low with a tilt.

## 2. Run it

```bash
markhor run demo/demo_table.yaml
```

markhor prints one line per stage as it goes:

```
markhor: target demo_table -> runs/demo_table
  astrometry    n/a (photometry_source table)
  photometry    done in 1 s (exit 0)
  spectrum      done in 3 s (exit 0)
  linefit       done in 111 s (exit 0)
  phot_correct  done in 1 s (exit 0)
  sed_fit       done in 54 s (exit 0)
  sed_products  done in 78 s (exit 0)
  calib_lines   done in 2 s (exit 0)
  sfr           done in 0 s (exit 0)
  ism           done in 3 s (exit 0)
  figure        done in 5 s (exit 0)
```

The whole run takes about five minutes on one core. Most of that is the emission-line fit and the
bagpipes fit. `astrometry` is marked n/a because a photometry table has no images to align.

Results go to `runs/demo_table/` under the folder you ran from. To put them somewhere else, set
`MARKHOR_OUTPUT_ROOT` or write a settings file ([installation.md](installation.md#settings)).

## 3. See what ran

```bash
markhor status demo/demo_table.yaml
```

```
markhor: target demo_table (runs/demo_table)
  stage         status   finished              seconds  freshness
  astrometry    n/a      2026-11-29T02:18:00       0.0  n/a
  photometry    ok       2026-11-29T02:18:02       1.4  fresh
  spectrum      ok       2026-11-29T02:18:06       3.3  fresh
  linefit       ok       2026-11-29T02:20:56     169.7  fresh
  ...
```

A stage is `fresh` when its settings and inputs are the same as when it ran. Run the same command
again and markhor skips every fresh stage. Change a setting and only the stages that depend on it
become `stale` and run again.

## 4. Look at the results

Each stage has a folder with its products, a `manifest.json` (what it used, how long it took) and a
`stage.log`.

| File | What is in it |
|---|---|
| `figure/demo_table_summary.pdf` | one page: the SED, the spectrum, the fitted lines, the diagnostics |
| `photometry/phot_raw.csv` | the band fluxes as measured |
| `linefit/ews.csv`, `linefit/linefit.pdf` | equivalent widths of the lines, and the fit drawn over the spectrum |
| `sed_products/sed_summary.json` | stellar mass, star-formation rate and dust from the bagpipes fit |
| `calib_lines/line_fluxes.csv` | line fluxes on the photometric flux scale |
| `sfr/sfr.json` | star-formation rate from the Balmer lines, with its dust correction |
| `ism/ism.json` | gas-phase oxygen abundance and line-ratio classes |

[outputs.md](outputs.md) lists every file and column. Start with the summary figure.

## 5. Compare with the truth

```bash
markhor demo --compare demo
```

This prints each recovered quantity next to the value that went in:

```
== demo_table (runs/demo_table)
quantity                                  truth        p16        p50        p84  kind           what may be quoted
f_nu(g) [uJy]                             1.846      1.811      1.867      1.922  measured       1.867 +0.055 -0.055
f_nu(r) [uJy]                             4.017      3.873      3.993      4.114  measured       3.99 +0.12 -0.12
f_nu(i) [uJy]                             5.024      5.043      5.194      5.344  measured       5.19 +0.15 -0.15
f_nu(z) [uJy]                             5.972      5.457      5.637      5.816  measured       5.64 +0.18 -0.18
dust:Av                                     0.4     0.1515     0.4463     0.9993  upper          < 1.34 (95%); cannot be below 0
exponential:age                               3       1.18      2.906      5.105  lower          > 0.59 (5%); cannot be above 10.05
exponential:massformed                      9.3      9.131      9.275      9.404  measured       9.27 +0.13 -0.14
exponential:metallicity                     0.4     0.1309     0.3546     0.7366  upper          < 0.98 (95%)
exponential:tau                               2      1.565      3.014      4.303  lower          > 1.04 (5%)
log M* [Msun]                             9.046      8.924      9.023      9.122  measured       9.02 +0.10 -0.10, given the model and its boxes
log SFR (SED, 100 Myr) [Msun/yr]        -0.5303    -0.7412    -0.4834   -0.04331  measured       -0.48 +0.44 -0.26, given the model and its boxes
F(OII_3727) [1e-17 erg/s/cm2]             4.523      4.585      4.759      4.953  measured       4.76 +0.19 -0.17
F(OII_3729) [1e-17 erg/s/cm2]             5.882        5.9      6.119      6.359  measured       6.12 +0.24 -0.22
F(Hbeta) [1e-17 erg/s/cm2]                4.382      4.275      4.421      4.565  measured       4.42 +0.14 -0.15
F(OIII_5008) [1e-17 erg/s/cm2]            15.84      15.18      15.52      15.86  measured       15.52 +0.34 -0.35
F(Halpha) [1e-17 erg/s/cm2]               14.07      13.38      13.72      14.07  measured       13.72 +0.35 -0.34
F(NII_6585) [1e-17 erg/s/cm2]             1.047      1.031      1.102      1.172  measured       1.102 +0.070 -0.071
log SFR (Halpha) [Msun/yr]              -0.5303    -0.6241    -0.5798    -0.5349  range          -0.69 to -0.51 (no dust, 5%, to with dust, 95%)
A_V (gas, Balmer decrement) [mag]           0.4     0.1656     0.2827     0.4029  upper          < 0.48 (95%); cannot be below 0
12 + log(O/H)                              8.35      8.315      8.354      8.393  measured       8.35 +0.04 -0.04
```

Your numbers should be close to these. Small differences come from the versions of the fitting
packages and from which sampler bagpipes uses.

Read the `kind` column before the numbers. The last column is what the result supports saying:

- `measured` means the data pinned the value down on both sides. Only these get a ± error.
- `upper` and `lower` are limits: the data rule out one side only. Here the stellar dust and the
  stellar metallicity are upper limits, and the age and the star-formation timescale are lower
  limits. "Cannot be below 0" and "cannot be above 10.05" name a physical bound: dust cannot be
  negative, and no star is older than the universe was at this redshift (10.05 Gyr).
- `range` appears for the line star-formation rate. The dust in the gas is itself only an upper
  limit, so the rate lies between its value with no dust correction and its value with the full one.
- `upper_prior`, `lower_prior`, `prior_shaped` and `unconstrained` (none in this table) mean the
  fit gave back the range it was allowed to explore. markhor prints no value for them.

Four broadband fluxes cannot pin down a stellar age, a star-formation timescale, a stellar
metallicity and a dust attenuation all at once, so those come out as limits. The band fluxes, the
mass formed, the line fluxes and the oxygen abundance are measured. Every measured value is within
two standard errors of the truth, and every limit and range contains it.

The stellar mass and the SED star-formation rate are computed from several parameters. "Given the
model and its boxes" is a reminder that they can shift a little if the allowed ranges of those
parameters change. This is the normal outcome for a real galaxy with a few bands too.
[priors.md](priors.md) explains how the kinds are decided and how to check your own fits.

## 6. The other route: images and a cube

```bash
markhor run demo/demo_ifu.yaml
```

This is the same galaxy given as four images, a segmentation map and an IFU cube. Now every stage
runs: `astrometry` finds the small offset that was put into the z image, `photometry` sums the
galaxy's segment in each band, and `spectrum` extracts the galaxy's spectrum from the cube. The
bagpipes fit uses the spectrum together with the photometry and solves for the cube's flux
calibration, so it takes longer: about half an hour in total on one core.

## 7. Change something and rerun

```bash
markhor run demo/demo_table.yaml --dry-run            # what would run, and why
markhor run demo/demo_table.yaml --from sfr           # rerun one stage and everything after it
markhor show demo/demo_table.yaml                     # every setting, defaults included
```

Try it: open `demo/demo_table.yaml`, add

```yaml
bagpipes:
  n_live: 200
```

under the existing `bagpipes:` block (keep its other lines), and run with `--dry-run`. markhor
reports that `sed_fit` would run again because its configuration changed, that the stages after it
would follow because their input changes, and that the photometry and the line fit stay fresh.

## Next

- Your own galaxy: [inputs.md](inputs.md) describes the two input routes and their file formats, and
  [examples/](../examples) has target files to copy.
- The notebooks in [tutorials/](../tutorials) go through each part in more detail.
- Many galaxies at once: [batch.md](batch.md).
