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
  astrometry    n/a                                0.0  n/a
  photometry    ok       2026-11-29T00:46:01       0.4  fresh
  spectrum      ok       2026-11-29T00:46:03       2.2  fresh
  linefit       ok       2026-11-29T00:47:52     108.6  fresh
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

<!-- COMPARE_BLOCK: pasted from the final demo run -->

Read the `kind` column before the numbers:

- `measured` means the data pinned the value down on both sides. Only these get a ± error.
- `upper` and `lower` are limits. The data rule out one side only.
- `prior_shaped` and `unconstrained` mean the fit gave back the range it was allowed to explore.
  The number printed is not a measurement, and markhor does not quote it as one.

Four broadband fluxes cannot pin down a stellar age, a star-formation timescale, a stellar
metallicity and a dust attenuation all at once, so several of those come out as limits or as not
measured. The stellar mass, the line fluxes, the line-based star-formation rate and the oxygen
abundance are measured. This is the normal outcome for a real galaxy with a few bands too.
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
