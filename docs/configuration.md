# Configuration

There are two kinds of file:

- a **target file** per galaxy, which names its data and any option you change;
- an optional **settings file** per machine, which says where output goes and which Python runs
  the stages ([installation.md](installation.md)).

Every option, with its default and a comment, is in
[`markhor/defaults.yaml`](../markhor/defaults.yaml). That file is the reference; this page explains
how the pieces fit and which options you are most likely to touch.

## How a target file is read

A target file overrides any subset of the defaults.

```yaml
target: {name: mygalaxy, ra: 150.0, dec: 2.0, z: 0.3}
paths: {data_dir: /data/me/mygalaxy}
lines:
  exclude: [OI_6302]        # change one option; everything else keeps its default
```

- **Unknown keys are errors.** A typo stops the run and the message names the file.
- **`markhor show target.yaml`** prints the full configuration after the defaults are merged in.
- **Includes.** `include: shared.yaml` (or a list) merges other YAML files underneath the target
  file, so settings common to many galaxies live in one place. Order of precedence, lowest first:
  defaults, the included files in order, the target file, then `config_overrides` from the
  settings file.
- **Bands merge by key.** A target file can change one field of a band defined in an included
  file by repeating its `key`, add a band with a new key, or remove one with
  `{key: g, drop: true}`.
- **Paths** are absolute, relative to `paths.data_dir`, or `markhor:<path>` for a file in the clone.
  `paths.data_dir` is absolute or relative to the target file's folder.

## What decides whether a stage reruns

Each stage records the configuration sections it depends on, a fingerprint of every input file,
and its outputs. `markhor run` skips a stage when none of these changed. So:

- changing `lines.mcmc.nsteps` reruns `linefit` and everything after it, but not the photometry;
- editing an image or a filter curve reruns the stages that read it;
- changing markhor's own code does not rerun anything by itself. `markhor status` reports
  "stage code changed"; use `--force` (or `--from <stage>`) when you want the new code applied.

## The options you are most likely to change

### Which data

| Option | Default | Meaning |
|---|---|---|
| `photometry_source` | `images` | `images`, or `table` to read `phot_table.file` |
| `spectrum_source` | `muse` | `muse` (a cube), `slit` (a 1-D spectrum) or `none` |
| `bands[].sed` | `true` | `false` keeps a band out of the SED fit (it is still measured) |

See [inputs.md](inputs.md) for the formats.

### Photometry and extraction (images and cube)

| Option | Default | Meaning |
|---|---|---|
| `segmap.segment_id` | the segment under the target | the galaxy's segment number |
| `segmap.aperture_arcsec` | none | a circular segment of this radius instead |
| `photometry.apply_astrometry` | `true` | place the segment with the measured WCS offsets |
| `photometry.empty_apertures.bands` | `[]` | bands whose flux error comes from copies of the segment on empty sky |
| `spectrum.background` | `masked` | local sky from spaxels near the galaxy and outside every source; `ring` uses an annulus |
| `spectrum.errors` | `empirical` | spectrum errors from apertures on empty sky, falling back to propagated variance |
| `muse.wave_medium` | `air` | the cube's wavelength convention: `air` or `vacuum` |
| `muse.valid_spaxels` | `stat` | which spaxels count as valid; `stat_edge` for a galaxy on the cube's edge |

### Line fit

| Option | Default | Meaning |
|---|---|---|
| `lines.fit` | `auto` | `auto` picks every candidate line the spectrum covers, or give a list |
| `lines.exclude` | `[]` | lines removed from the automatic list |
| `lines.tie_widths` | `true` | one velocity width shared by all lines |
| `lines.sigma_v_bounds` | `[10, 500]` | km/s |
| `lines.dz_bound` | `0.002` | how far the line redshift may move from `target.z` |
| `lines.sky_lines`, `sky_half_width` | six lines, 10 Å | pixels masked around night-sky lines |
| `lines.mcmc.nwalkers`, `nsteps`, `burnin` | 60, 3000, 1000 | the emcee run |

### SED fit

| Option | Default | Meaning |
|---|---|---|
| `bagpipes.fit_instructions` | exponential star-formation history, Calzetti dust | passed to bagpipes; this is where the model and its priors are set |
| `bagpipes.photometry` | `mag` | `flux` fits signed fluxes, so non-detections can enter. Set `flux` in new target files (the demo and the examples do); `mag` remains the default so that older target files keep their results. |
| `bagpipes.use_spectrum` | `true` | fit the cube spectrum with the photometry; must be `false` for a 1-D spectrum |
| `bagpipes.wave_range` | all valid pixels | the part of the spectrum that is fitted, vacuum Å |
| `bagpipes.phot_err_floor` | `0.0` | fractional error added in quadrature to every band |
| `bagpipes.calib.order` | `1` | order of the polynomial that matches the spectrum's flux scale to the photometry |
| `bagpipes.n_live` | `400` | nested-sampling live points |
| `bagpipes.seed` | `1` | makes the fit repeatable |

The default priors are wide and flat (age log-uniform over 0.1 Myr to 15 Gyr, τ 0.01 to 5 Gyr,
A_V 0 to 2, metallicity 0.01 to 1.2 solar). With few bands several of them are not constrained
by the data; see [priors.md](priors.md).

### Star-formation rate and metallicity

| Option | Default | Meaning |
|---|---|---|
| `sfr.recipe` | `auto` | the Balmer line used: the first fitted of Hα, Hβ, Hγ, Hδ |
| `sfr.dust` | `auto` | Balmer decrement when its S/N allows, else no correction (the SFR is then a lower limit) |
| `sfr.min_snr_line` | `2.0` | below this the line SFR is an upper limit |
| `ism.min_snr` | `3.0` | weaker lines enter the metallicity as upper limits |
| `ism.metallicity.indices` | `auto` | the independent set of R2, R3, N2, S2 that is available |
| `ism.metallicity.grid` | `[7.0, 9.3, 0.005]` | the 12 + log(O/H) grid, with a flat prior |

### Figure

| Option | Default | Meaning |
|---|---|---|
| `figure.stamp_size_kpc` | `50` | side of the image stamps |
| `figure.line_panels` | up to five by priority | which lines get a panel |
| `figure.sed_xlim` | automatic | wavelength range of the SED panel, Å |
| `figure.sfms_logm_range` | `[7.0, 9.5]` | mass range of the main-sequence panel |

## Options that need modules outside this package

`defaults.yaml` also documents options whose code is not part of this distribution:
forward-modelled photometry and extraction (`photometry.method: fwdmodel`,
`spectrum.extraction: fwdmodel`), quasar-light subtraction (`qso_subtraction`), the template
check of an HST "peg" (`photometry.peg`) and the environment panel. Leaving them at their
defaults keeps them off. Asking for one gives an error that names the missing module.

One default does assume a survey catalogue: `reddening.source: catalog` looks up a band's Galactic
extinction there when the band has no `a_lambda`. Give every band its `a_lambda` (and, to be
explicit, set `reddening: {source: table}`).
