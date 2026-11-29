"""A synthetic galaxy with known answers, for the tutorials and for checking an installation.

    markhor demo --out demo            # writes demo/data/, two target files and demo/truth.json
    markhor run demo/demo_ifu.yaml     # route 1: images + segmentation map + cube
    markhor run demo/demo_table.yaml   # route 2: photometry table + 1-D spectrum
    markhor demo --compare demo        # recovered values next to the truth

One star-forming galaxy at z = 0.3 is written in the two forms the pipeline reads:

  ifu     data/cube.fits (DATA + STAT, air wavelengths, a known flux-calibration error), four images
          data/{g,r,i,z}.fits with field stars (the z image's WCS is off by a known amount) and the
          segmentation map data/seg.fits
  table   data/phot.csv (the four band fluxes) and data/spec1d.fits (a 1-D spectrum that lost a known
          share of the light and has a tilted response)

Its stellar continuum is one bagpipes model (markhor/data/demo_sed.npz, written once by
``build_template``), of the family the default fit uses: an exponential star-formation history with
Calzetti dust. Its emission lines follow from that model's star-formation rate (the Halpha
calibration of the sfr stage), a chosen gas-phase oxygen abundance (the Curti et al. 2020
calibrations of the ism stage), Case B Balmer ratios and the same dust. Every number that went in is
in truth.json, so a notebook can put the recovered values next to them (``compare``).

Only the noise depends on ``--seed``.
"""

import json
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np

from markhor import lines as L

TEMPLATE = Path(__file__).resolve().parent / "data" / "demo_sed.npz"

RA0, DEC0, Z = 150.0, 2.0, 0.3
COSMOLOGY = "FlatLambdaCDM(H0=70, Om0=0.3)"
# the bagpipes model of the continuum (build_template)
SED_MODEL = OrderedDict([("age", 3.0), ("tau", 2.0), ("massformed", 9.3), ("metallicity", 0.4), ("Av", 0.4)])
# the gas
OH12 = 8.35                 # 12 + log(O/H)
SIGMA_V = 45.0              # km/s
LOG_C_HALPHA = 41.27        # log L(Halpha) - log SFR (the sfr stage's default)
OII_RATIO = 1.3             # [OII] 3729 / 3727
SII_RATIO = 1.3             # [SII] 6718 / 6732
OI_HALPHA = 0.03
NEIII_OIII = 0.08           # [NeIII] 3869 / [OIII] 5008
# Galactic extinction of the bands [mag]
BANDS = OrderedDict([("g", 0.065), ("r", 0.043), ("i", 0.032), ("z", 0.024)])
FILTER_FILES = {b: "markhor:filters/decam_{}.txt".format(b) for b in BANDS}
# geometry
GALAXY_SIGMA = 0.50         # arcsec: the galaxy as seen (a Gaussian, seeing included)
SEGMENT_RADIUS = 1.8        # arcsec: the galaxy's segment (holds 99.8% of that Gaussian)
STAR_SIGMA = 0.45
IMAGE_SCALE, IMAGE_N, IMAGE_ZP, IMAGE_SKY = 0.26, 161, 30.0, 50.0
N_STARS = 14
Z_OFFSET = (0.10, -0.06)    # arcsec east, north: where the z image's WCS puts every source, relative to truth
CUBE_SCALE, CUBE_N = 0.2, 41
CUBE_WAVE = (4750.0, 1.25, 3681)          # first air wavelength, step, planes
CUBE_CALIB = (0.90, 0.05)                 # cube flux = truth x c0 (1 + tilt t), t from -1 (blue) to 1 (red)
CUBE_SNR = 4.0                            # continuum S/N per wavelength pixel of the summed segment
SKY_LINES_AIR = (5577.34, 6300.30, 7914.0)
SPEC1D_WAVE = (4700.0, 1.0, 4601)         # vacuum
SPEC1D_FWHM = 3.0                         # Angstrom, constant
SPEC1D_LOSS = (0.55, 0.08)                # 1-D spectrum = truth x loss (1 + tilt t)
SPEC1D_SNR = 12.0
PHOT_FRAC_ERR = 0.03


# ---------------------------------------------------------------------------
# the truth
# ---------------------------------------------------------------------------

def _bagpipes_version():
    try:
        import pkg_resources
        return str(pkg_resources.get_distribution("bagpipes").version)
    except Exception:
        return "unknown"


def build_template(path=TEMPLATE, z=Z, model=SED_MODEL):
    """Write the continuum template with bagpipes (needs bagpipes; run once, the file is shipped).

    The model's full spectrum [erg/s/cm2/A] on bagpipes' own wavelength grid x (1 + z), with its
    living stellar mass and its star-formation rate averaged over 100 Myr.
    """
    import bagpipes
    comp = {"redshift": float(z),
            "exponential": {"age": model["age"], "tau": model["tau"], "massformed": model["massformed"],
                            "metallicity": model["metallicity"]},
            "dust": {"type": "Calzetti", "Av": model["Av"]}}
    mg = bagpipes.model_galaxy(comp, spec_wavs=np.arange(4000.0, 9500.0, 5.0))
    wave = np.asarray(mg.wavelengths, dtype=float) * (1.0 + float(z))
    keep = (wave > 2500.0) & (wave < 30000.0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(path), wave_model=wave[keep], flam=np.asarray(mg.spectrum_full, dtype=float)[keep], z=float(z),
        logmstar=float(mg.sfh.stellar_mass), sfr=float(mg.sfh.sfr), bagpipes_version=_bagpipes_version(),
        **{k: float(v) for k, v in model.items()})
    return path


def load_template(path=TEMPLATE):
    """The continuum template: observed vacuum wavelengths [A], f_lambda [erg/s/cm2/A] and its
    parameters."""
    with np.load(str(path)) as d:
        out = {k: (d[k] if d[k].ndim else d[k].item()) for k in d.files}
    out["wave_vac"] = np.asarray(L.model_to_vac(out["wave_model"], out["z"]), dtype=float)
    return out


def luminosity_distance_cm(z, cosmology=COSMOLOGY):
    from markhor.cosmo import get_cosmology
    return float(get_cosmology(cosmology).luminosity_distance(z).to("cm").value)


def line_fluxes(tpl):
    """{line: (observed flux, dust-corrected flux)} [erg/s/cm2] of the emission lines."""
    from markhor import ism, sfr
    d_l = luminosity_distance_cm(tpl["z"])
    halpha = tpl["sfr"] * 10.0 ** LOG_C_HALPHA / (4.0 * math.pi * d_l ** 2)
    hbeta = halpha / L.CASE_B["Halpha"]
    r2, r3 = (10.0 ** float(ism.curti_log_ratio(k, OH12)) for k in ("R2", "R3"))
    n2, s2 = (10.0 ** float(ism.curti_log_ratio(k, OH12)) for k in ("N2", "S2"))
    intrinsic = OrderedDict([
        ("OII_3727", r2 * hbeta / (1.0 + OII_RATIO)), ("OII_3729", r2 * hbeta * OII_RATIO / (1.0 + OII_RATIO)),
        ("NeIII_3869", NEIII_OIII * r3 * hbeta),
        ("Hdelta", L.CASE_B["Hdelta"] * hbeta), ("Hgamma", L.CASE_B["Hgamma"] * hbeta), ("Hbeta", hbeta),
        ("OIII_4960", r3 * hbeta / 2.98), ("OIII_5008", r3 * hbeta),
        ("OI_6302", OI_HALPHA * halpha), ("NII_6549", n2 * halpha / 2.96), ("Halpha", halpha),
        ("NII_6585", n2 * halpha),
        ("SII_6718", s2 * halpha * SII_RATIO / (1.0 + SII_RATIO)), ("SII_6732", s2 * halpha / (1.0 + SII_RATIO)),
    ])
    out = OrderedDict()
    for name, flux in intrinsic.items():
        a = float(sfr.line_attenuation(name, tpl["Av"]))
        out[name] = (flux * 10.0 ** (-0.4 * a), flux)
    return out


def continuum(tpl, wave_vac):
    return np.interp(np.asarray(wave_vac, dtype=float), tpl["wave_vac"], tpl["flam"])


def emission(wave, medium, lsf, fluxes, z=Z, sigma_v=SIGMA_V):
    """The lines on an ascending grid ``wave`` of that medium: the line fit's own profile (Gaussians
    of sigma_v and the LSF, integrated over each pixel)."""
    from markhor.linefit.model import pixel_integrated_lines
    names = list(fluxes)
    centres = [L.observed_wavelength(n, z, medium) for n in names]
    return pixel_integrated_lines(wave, [fluxes[n][0] for n in names], [sigma_v] * len(names), centres, lsf=lsf)


def band_fluxes(tpl, fluxes, root=None):
    """{band: f_nu [uJy]} of the whole galaxy (continuum + lines), before Galactic extinction."""
    from markhor.config import MARKHOR_ROOT
    from markhor.filters import load_filter
    root = Path(root or MARKHOR_ROOT)
    wave = np.arange(3400.0, 10800.0, 0.5)
    flam = continuum(tpl, wave) + emission(wave, "vacuum", "fwhm_poly:1.0", fluxes, z=tpl["z"])
    out = OrderedDict()
    for band in BANDS:
        filt = load_filter(str(root / FILTER_FILES[band][len("markhor:"):]), name=band)
        out[band] = filt.mean_flambda_as_fnu(wave, flam) * 1e29
    return out


def truth(root=None):
    """Everything that went into the demo data, as a JSON-able dict."""
    from markhor import ism
    tpl = load_template()
    fluxes = line_fluxes(tpl)
    fnu = band_fluxes(tpl, fluxes, root)
    return OrderedDict([
        ("z", tpl["z"]), ("ra", RA0), ("dec", DEC0), ("cosmology", COSMOLOGY),
        ("sed", OrderedDict([("model", "exponential star-formation history, Calzetti dust (bagpipes {})".format(
                                 tpl.get("bagpipes_version", "?"))),
                             ("age", tpl["age"]), ("tau", tpl["tau"]), ("massformed", tpl["massformed"]),
                             ("metallicity", tpl["metallicity"]), ("Av", tpl["Av"]),
                             ("logmstar", tpl["logmstar"]), ("sfr", tpl["sfr"]),
                             ("log_sfr", math.log10(tpl["sfr"]))])),
        ("gas", OrderedDict([("oh12", OH12), ("sigma_v_kms", SIGMA_V), ("Av", tpl["Av"]),
                             ("log_sfr_halpha", math.log10(tpl["sfr"])),
                             ("indices", OrderedDict((k, float(ism.curti_log_ratio(k, OH12)))
                                                     for k in ("R2", "R3", "N2", "S2")))])),
        ("lines", OrderedDict((n, OrderedDict([("flux_observed", f[0]), ("flux_dust_corrected", f[1])]))
                              for n, f in fluxes.items())),
        ("bands", OrderedDict((b, OrderedDict([("fnu_ujy", fnu[b]), ("a_lambda", BANDS[b]),
                                               ("fnu_observed_ujy", fnu[b] * 10.0 ** (-0.4 * BANDS[b]))]))
                              for b in BANDS)),
        ("ifu", OrderedDict([("cube_calibration", OrderedDict([("c0", CUBE_CALIB[0]), ("tilt", CUBE_CALIB[1])])),
                             ("z_image_offset_arcsec", list(Z_OFFSET)), ("continuum_snr", CUBE_SNR)])),
        ("table", OrderedDict([("spec1d_loss", OrderedDict([("factor", SPEC1D_LOSS[0]), ("tilt", SPEC1D_LOSS[1])])),
                               ("spec1d_fwhm_angstrom", SPEC1D_FWHM), ("continuum_snr", SPEC1D_SNR),
                               ("phot_frac_err", PHOT_FRAC_ERR)])),
    ])


# ---------------------------------------------------------------------------
# the data
# ---------------------------------------------------------------------------

def _tan_header(scale, n, ra=RA0, dec=DEC0):
    from astropy.io import fits
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
    h["CUNIT1"], h["CUNIT2"] = "deg", "deg"
    h["CRVAL1"], h["CRVAL2"] = ra, dec
    h["CRPIX1"], h["CRPIX2"] = (n + 1) / 2.0, (n + 1) / 2.0
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -scale / 3600.0, 0.0, 0.0, scale / 3600.0
    return h


def _offsets_arcsec(header, shape):
    """(east, north) of every pixel from (RA0, DEC0) [arcsec]."""
    from astropy.wcs import WCS
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    ra, dec = WCS(header).celestial.all_pix2world(xx.astype(float), yy.astype(float), 0)
    return (ra - RA0) * math.cos(math.radians(DEC0)) * 3600.0, (dec - DEC0) * 3600.0


def _gauss(dx, dy, x0, y0, sigma):
    g = np.exp(-0.5 * ((dx - x0) ** 2 + (dy - y0) ** 2) / sigma ** 2)
    return g / g.sum()


def star_field():
    """[(east, north, g-band AB mag)] of the field stars: fixed, away from the galaxy and from each
    other. In the other bands they have the galaxy's colours (``write_images``)."""
    rng = np.random.RandomState(20261128)
    half = 0.5 * IMAGE_SCALE * IMAGE_N - 3.0
    stars = []
    while len(stars) < N_STARS:
        x, y = rng.uniform(-half, half, 2)
        if math.hypot(x, y) < 6.0 or any(math.hypot(x - s[0], y - s[1]) < 4.5 for s in stars):
            continue
        stars.append((float(x), float(y), 19.6 + 0.13 * len(stars)))
    return stars


def write_images(data_dir, fnu, rng):
    """g, r, i, z images in counts (AB zero point IMAGE_ZP) on a flat sky, Galactic extinction in
    them; the z image's WCS is shifted by Z_OFFSET. Returns the per-pixel noise of each band."""
    from astropy.io import fits
    stars = star_field()
    noise = {}
    first = next(iter(BANDS))
    counts_first = fnu[first] * 10.0 ** (-0.4 * BANDS[first]) * 10.0 ** (0.4 * (IMAGE_ZP - 23.9))
    for band, a_lambda in BANDS.items():
        h = _tan_header(IMAGE_SCALE, IMAGE_N)
        dx, dy = _offsets_arcsec(h, (IMAGE_N, IMAGE_N))
        counts = fnu[band] * 10.0 ** (-0.4 * a_lambda) * 10.0 ** (0.4 * (IMAGE_ZP - 23.9))
        img = counts * _gauss(dx, dy, 0.0, 0.0, GALAXY_SIGMA)
        # the stars have the galaxy's colours, and the noise follows the galaxy's counts: a star is
        # as bright against the noise in every band, so every band measures its offset from the
        # same stars
        colour = counts / counts_first
        for x, y, mag in stars:
            img += colour * 10.0 ** (-0.4 * (mag - IMAGE_ZP)) * _gauss(dx, dy, x, y, STAR_SIGMA)
        n_seg = math.pi * (SEGMENT_RADIUS / IMAGE_SCALE) ** 2
        noise[band] = counts * PHOT_FRAC_ERR / math.sqrt(n_seg)
        img = img + IMAGE_SKY + rng.normal(0.0, noise[band], img.shape)
        if band == "z":         # the header places every source Z_OFFSET away from where it is
            h["CRVAL1"] = RA0 + Z_OFFSET[0] / 3600.0 / math.cos(math.radians(DEC0))
            h["CRVAL2"] = DEC0 + Z_OFFSET[1] / 3600.0
        h["BUNIT"], h["MAGZERO"] = "counts", IMAGE_ZP
        fits.PrimaryHDU(img.astype(np.float32), header=h).writeto(str(data_dir / "{}.fits".format(band)),
                                                                overwrite=True)
    return noise


def write_segmap(data_dir):
    """Segmentation map on the image grid: the galaxy is segment 1, the stars 2, 3, ..."""
    from astropy.io import fits
    h = _tan_header(IMAGE_SCALE, IMAGE_N)
    dx, dy = _offsets_arcsec(h, (IMAGE_N, IMAGE_N))
    seg = np.zeros((IMAGE_N, IMAGE_N), dtype=np.int32)
    for k, (x, y, _) in enumerate(star_field()):
        seg[np.hypot(dx - x, dy - y) < 3.5 * STAR_SIGMA] = k + 2
    seg[np.hypot(dx, dy) < SEGMENT_RADIUS] = 1
    fits.PrimaryHDU(seg, header=h).writeto(str(data_dir / "seg.fits"), overwrite=True)


def write_cube(data_dir, tpl, fluxes, rng):
    """The cube in 1e-20 erg/s/cm2/A per spaxel on air wavelengths: the galaxy x CUBE_CALIB, a flat
    residual background and noise (larger on a few sky lines), with the variance in STAT."""
    from astropy.io import fits
    w0, dw, nw = CUBE_WAVE
    wave_air = w0 + dw * np.arange(nw)
    total = continuum(tpl, L.air_to_vac(wave_air)) + emission(wave_air, "air", "muse_udf", fluxes, z=tpl["z"])
    t = np.linspace(-1.0, 1.0, nw)
    total = total * CUBE_CALIB[0] * (1.0 + CUBE_CALIB[1] * t) / 1e-20
    h = _tan_header(CUBE_SCALE, CUBE_N)
    dx, dy = _offsets_arcsec(h, (CUBE_N, CUBE_N))
    profile = _gauss(dx, dy, 0.0, 0.0, GALAXY_SIGMA)
    n_seg = math.pi * (SEGMENT_RADIUS / CUBE_SCALE) ** 2
    sigma0 = float(np.median(total)) / (CUBE_SNR * math.sqrt(n_seg))
    sigma = np.full(nw, sigma0)
    for sky in SKY_LINES_AIR:
        sigma[np.abs(wave_air - sky) < 2.0] *= 5.0
    data = (total[:, None, None] * profile[None] + 2.0 * sigma0
            + rng.normal(0.0, 1.0, (nw, CUBE_N, CUBE_N)) * sigma[:, None, None])
    var = np.broadcast_to((sigma ** 2)[:, None, None], data.shape)
    h["CTYPE3"], h["CUNIT3"], h["CRVAL3"], h["CRPIX3"], h["CD3_3"] = "AWAV", "Angstrom", w0, 1.0, dw
    for k in ("CD1_3", "CD2_3", "CD3_1", "CD3_2"):
        h[k] = 0.0
    hd, hs = h.copy(), h.copy()
    hd["BUNIT"] = "10**-20 erg Angstrom-1 s-1 cm-2"
    hs["BUNIT"] = "10**-40 erg2 Angstrom-2 s-2 cm-4"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data.astype(np.float32), hd, name="DATA"),
                  fits.ImageHDU(np.array(var, dtype=np.float32), hs, name="STAT")]).writeto(
        str(data_dir / "cube.fits"), overwrite=True)


def write_phot_table(data_dir, fnu, rng):
    """phot.csv: the observed band fluxes (Galactic extinction in them) with their errors."""
    rows = ["# demo photometry: total fluxes as observed; a_lambda is the Galactic extinction of the band",
            "band,fnu_ujy,fnu_ujy_err,a_lambda"]
    for band, a_lambda in BANDS.items():
        f = fnu[band] * 10.0 ** (-0.4 * a_lambda)
        err = PHOT_FRAC_ERR * f
        rows.append("{},{:.6g},{:.6g},{}".format(band, f + rng.normal(0.0, err), err, a_lambda))
    (data_dir / "phot.csv").write_text("\n".join(rows) + "\n")


def write_spec1d(data_dir, tpl, fluxes, rng):
    """spec1d.fits: WAVE (vacuum), FLUX, ERR of a 1-D spectrum that holds SPEC1D_LOSS of the light,
    with a constant LSF of SPEC1D_FWHM."""
    from astropy.io import fits
    w0, dw, nw = SPEC1D_WAVE
    wave = w0 + dw * np.arange(nw)
    lsf = "fwhm_poly:{},0.0".format(SPEC1D_FWHM)
    total = continuum(tpl, wave) + emission(wave, "vacuum", lsf, fluxes, z=tpl["z"])
    t = np.linspace(-1.0, 1.0, nw)
    total = total * SPEC1D_LOSS[0] * (1.0 + SPEC1D_LOSS[1] * t) / 1e-17
    sigma = float(np.median(total)) / SPEC1D_SNR
    cols = [fits.Column(name="WAVE", format="D", unit="Angstrom", array=wave),
            fits.Column(name="FLUX", format="D", array=total + rng.normal(0.0, sigma, nw)),
            fits.Column(name="ERR", format="D", array=np.full(nw, sigma))]
    table = fits.BinTableHDU.from_columns(cols, name="SPECTRUM")
    table.header["BUNIT"] = "1e-17 erg/s/cm2/Angstrom (relative: only part of the light)"
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(str(data_dir / "spec1d.fits"), overwrite=True)


IFU_TARGET = """\
# Route 1: images + segmentation map + cube. Written by `markhor demo`.
target:
  name: demo_ifu
  ra: {ra}
  dec: {dec}
  z: {z}
paths:
  data_dir: {data_dir}
muse:
  cube: cube.fits
  wave_medium: air
segmap:
  file: seg.fits
reddening:
  source: table            # every band gives its own a_lambda
bands:
{bands}
astrometry:
  include_muse: false      # the cube holds one source: too few to measure its offset
  region: all
bagpipes:
  photometry: flux
  n_live: 200              # half the default, to keep the demo short
"""

TABLE_TARGET = """\
# Route 2: a photometry table + a 1-D spectrum. Written by `markhor demo`.
target:
  name: demo_table
  ra: {ra}
  dec: {dec}
  z: {z}
paths:
  data_dir: {data_dir}
photometry_source: table
phot_table:
  file: phot.csv
bands:
{bands}
spectrum_source: slit      # a 1-D spectrum (any instrument)
slit:
  file: spec1d.fits
  format: table
  medium: vacuum
  flux: relative           # only part of the light: the lines are scaled by the photometric fit
  lsf_fwhm: {fwhm}
  lsf_floor: 1.0
bagpipes:
  photometry: flux
  use_spectrum: false      # a 1-D spectrum is not fitted; its lines are calibrated against the fit
"""


def write_targets(out, data_dir, route="both"):
    ifu_bands = "\n".join(
        "  - {{key: {b}, label: '${b}$', image: {b}.fits, filter_curve: '{f}', flux_method: as_is, "
        "mag_method: zeropoint, zp: {zp}, a_lambda: {a}}}".format(b=b, f=FILTER_FILES[b], zp=IMAGE_ZP, a=a)
        for b, a in BANDS.items())
    table_bands = "\n".join("  - {{key: {b}, label: '${b}$', filter_curve: '{f}'}}".format(b=b, f=FILTER_FILES[b])
                            for b in BANDS)
    common = dict(ra=RA0, dec=DEC0, z=Z, data_dir=str(data_dir))
    if route in ("ifu", "both"):
        (out / "demo_ifu.yaml").write_text(IFU_TARGET.format(bands=ifu_bands, **common))
    if route in ("table", "both"):
        (out / "demo_table.yaml").write_text(TABLE_TARGET.format(bands=table_bands, fwhm=SPEC1D_FWHM, **common))


def write_demo(out, route="both", seed=0):
    """Write the demo data, target files and truth.json under ``out``; returns the truth dict.

    ``route`` ifu or table writes only that route's files and leaves the other's alone. Each file has
    its own noise stream, so a file is the same whichever route option wrote it."""
    if route not in ("ifu", "table", "both"):
        raise ValueError("route must be ifu, table or both")
    out = Path(out).resolve()
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    def rng(k):                 # an independent noise stream per file
        return np.random.RandomState([int(seed), k])

    tpl = load_template()
    fluxes = line_fluxes(tpl)
    fnu = band_fluxes(tpl, fluxes)
    if route in ("ifu", "both"):
        write_images(data_dir, fnu, rng(1))
        write_segmap(data_dir)
        write_cube(data_dir, tpl, fluxes, rng(2))
    if route in ("table", "both"):
        write_phot_table(data_dir, fnu, rng(3))
        write_spec1d(data_dir, tpl, fluxes, rng(4))
    write_targets(out, data_dir, route)
    t = truth()
    t["seed"] = int(seed)
    with open(str(out / "truth.json"), "w") as fh:
        json.dump(t, fh, indent=2)
    return t


# ---------------------------------------------------------------------------
# recovered against truth
# ---------------------------------------------------------------------------

def _pct(d):
    return (d["p16"], d["p50"], d["p84"]) if d else (None, None, None)


def compare(run_dir, truth):
    """Recovered values of one finished run next to the truth.

    ``run_dir`` is the target's run directory (<output_root>/demo_ifu or demo_table). Returns a list
    of dicts: quantity, truth, p16, p50, p84, kind, quote and note. ``kind`` says how the value may
    be read:

    - the fitted SED parameters, the stellar mass and the SED star-formation rate get the kind of
      markhor.priorcheck.sed_check (measured, upper, lower, upper_prior, lower_prior, prior_shaped,
      unconstrained); the mass and the rate are derived from several parameters and are checked
      against those parameters' bounds only, so their quote says "given the model and its boxes";
    - a line is ``measured`` when the ism stage detected it, else ``upper`` with its limit;
    - the gas A_V is checked against its physical floor of zero;
    - the line star-formation rate is ``measured`` when the dust correction is; when the gas A_V is
      an upper limit it is a ``range``, from the rate without dust to the 95% point with dust.

    Stages that did not run are left out.
    """
    import csv
    from markhor import priorcheck
    run_dir = Path(run_dir)
    rows = []

    def add(quantity, true, p16, p50, p84, kind, quote=None, note=""):
        if p50 is None:
            return
        if quote is None:
            quote = "{:.3g} +{:.2g} -{:.2g}".format(p50, p84 - p50, p50 - p16)
        rows.append(OrderedDict([("quantity", quantity), ("truth", true), ("p16", p16), ("p50", p50), ("p84", p84),
                                 ("kind", kind), ("quote", quote), ("note", note)]))

    def load(stage, name):
        path = run_dir / stage / name
        if not path.is_file():
            return None
        with open(str(path)) as fh:
            return json.load(fh)

    # --- photometry: dereddened band fluxes, lines still in them
    phot = run_dir / "photometry" / "phot_raw.csv"
    if phot.is_file():
        with open(str(phot)) as fh:
            for r in csv.DictReader(fh):
                f, e = float(r["fnu_dered_ujy"]), float(r["fnu_dered_ujy_err"])
                add("f_nu({}) [uJy]".format(r["band"]), truth["bands"][r["band"]]["fnu_ujy"], f - e, f, f + e,
                    "measured", note="dereddened flux +- 1 sigma")

    # --- astrometry: the offset put into the z image
    off = load("astrometry", "offsets.json")
    if off and (off.get("offsets") or {}).get("z"):
        z = off["offsets"]["z"]
        for axis, key, true in (("east", "dra", truth["ifu"]["z_image_offset_arcsec"][0]),
                                ("north", "ddec", truth["ifu"]["z_image_offset_arcsec"][1])):
            v, e = z[key + "_arcsec"], z[key + "_err"]
            add("z-image offset {} [arcsec]".format(axis), true, v - e, v, v + e, "measured",
                note="measured offset +- 1 sigma")

    # --- the SED fit: every fitted parameter against its prior and the other parameters' bounds
    post = run_dir / "sed_products" / "sed_posteriors.npz"
    if post.is_file() and (run_dir / "sed_fit" / "fit_settings.json").is_file():
        results, priors = priorcheck.sed_check(run_dir)
        true = {"exponential:age": truth["sed"]["age"], "exponential:tau": truth["sed"]["tau"],
                "exponential:massformed": truth["sed"]["massformed"],
                "exponential:metallicity": truth["sed"]["metallicity"], "dust:Av": truth["sed"]["Av"],
                # the calibration undoes the flux error put into the cube (to first order)
                "calib:0": 1.0 / CUBE_CALIB[0], "calib:1": -CUBE_CALIB[1] / CUBE_CALIB[0],
                "logmstar": truth["sed"]["logmstar"], "logsfr": truth["sed"]["log_sfr"]}
        labels = {"logmstar": "log M* [Msun]", "logsfr": "log SFR (SED, 100 Myr) [Msun/yr]"}
        for name, res in results.items():
            quote = priorcheck.quote(res)
            if res["derived"]:
                if res["kind"] in priorcheck.QUOTABLE:
                    quote += ", given the model and its boxes"
                note = "derived from several parameters; checked against their bounds only"
            else:
                prior = priors[name]
                if prior["gaussian"] is not None:
                    shape = "Gaussian({:g}, {:g}) on [{:g}, {:g}]".format(prior["gaussian"][0], prior["gaussian"][1],
                                                                        prior["lo"], prior["hi"])
                else:
                    shape = "flat in {} on [{:g}, {:.4g}]".format("log10" if prior["log"] else "the value",
                                                                 prior["lo"], prior["hi"])
                note = "prior: {}{}; width ratio {:.2f}".format(
                    shape, " ({})".format(prior["note"]) if prior["note"] else "", res["width_ratio"])
            for side in ("lo", "hi"):
                if res["why_" + side]:
                    note += "; {} side {}".format("low" if side == "lo" else "high", priorcheck.side_text(res, side))
            add(labels.get(name, name), true.get(name), res["p16"], res["p50"], res["p84"], res["kind"], quote, note)

    # --- lines: a line counts as detected when the ism stage says so (its S/N is that of the
    # measured flux, before the stellar absorption under a Balmer line is added back)
    table = run_dir / "calib_lines" / "line_fluxes.csv"
    ism = load("ism", "ism.json")
    if table.is_file():
        with open(str(table)) as fh:
            for r in csv.DictReader(fh):
                if r["line"] not in ("OII_3727", "OII_3729", "Hbeta", "OIII_5008", "Halpha", "NII_6585"):
                    continue
                entry = ((ism or {}).get("lines") or {}).get(r["line"])
                snr = float(entry["snr"]) if entry else float(r["snr"])
                detected = bool(entry["detected"]) if entry else snr >= 3
                quote, note = None, "calibrated flux; S/N {:.1f}".format(snr)
                if not detected:
                    limit = (entry or {}).get("limit") or {}
                    quote = ("< {:.3g} ({:g} sigma, as observed)".format(limit["flux_obs"] * 1e17, limit["nsigma"])
                             if limit.get("flux_obs") is not None else "not detected")
                add("F({}) [1e-17 erg/s/cm2]".format(r["line"]),
                    truth["lines"][r["line"]]["flux_observed"] * 1e17,
                    float(r["flux_p16"]) * 1e17, float(r["flux_p50"]) * 1e17, float(r["flux_p84"]) * 1e17,
                    "measured" if detected else "upper", quote=quote, note=note)
    sfr = load("sfr", "sfr.json")
    if sfr:
        dust = sfr.get("dust") or {}
        draws = run_dir / "sfr" / "sfr_draws.npz"
        av_res = None
        if dust.get("av_gas") and draws.is_file():
            with np.load(str(draws), allow_pickle=False) as d:
                av_draws, sfr_draws, a_line = d["av_gas"], d["logsfr"], d["a_line"]
            # zero is a physical floor; the upper end of the range only gives the check a box
            av_res = priorcheck.classify(av_draws, 0.0, max(5.0, 2.0 * float(np.max(av_draws))), physical_lo=True)
        kind = {"value": "measured"}.get(sfr.get("logsfr_line_kind"), sfr.get("logsfr_line_kind"))
        quote, note = None, "dust: {}".format(dust.get("method"))
        if kind == "measured" and av_res is not None and av_res["kind"] != "measured":
            # the dust correction is a limit: the rate lies between no dust and the corrected rate
            ok = np.isfinite(sfr_draws) & np.isfinite(a_line)
            low = float(np.percentile((sfr_draws - 0.4 * a_line)[ok], 5))
            high = float(np.percentile(sfr_draws[ok], 95))
            kind, quote = "range", "{:.2f} to {:.2f} (no dust, 5%, to with dust, 95%)".format(low, high)
            note += "; the gas A_V is an upper limit, so the dust correction is too"
        add("log SFR ({}) [Msun/yr]".format(sfr.get("line")), truth["gas"]["log_sfr_halpha"],
            *_pct(sfr.get("logsfr_line")), kind=kind, quote=quote, note=note)
        if dust.get("av_gas"):
            lines_used = "/".join((dust.get("decrement") or {}).get("lines", []))
            add("A_V (gas, Balmer decrement) [mag]", truth["gas"]["Av"], *_pct(dust["av_gas"]),
                kind=av_res["kind"] if av_res else "measured",
                quote=priorcheck.quote(av_res) if av_res else None,
                note="from {}; {:.0f}% of the draws at the floor of zero".format(
                    lines_used, 100.0 * float((dust.get("decrement") or {}).get("frac_floored") or 0.0)))
    if ism and (ism.get("metallicity") or {}).get("available"):
        m = ism["metallicity"]
        lo, hi = m["grid"][0], m["grid"][1]
        draws = run_dir / "ism" / "ism_draws.npz"
        kind, quote, note = "measured", None, "indices " + ", ".join(m.get("indices_used", []))
        if draws.is_file():
            with np.load(str(draws), allow_pickle=False) as d:
                res = priorcheck.classify(d["oh12"], lo, hi)
            kind, quote = res["kind"], priorcheck.quote(res)
            note += "; prior: flat on [{:g}, {:g}]; width ratio {:.2f}".format(lo, hi, res["width_ratio"])
        add("12 + log(O/H)", truth["gas"]["oh12"], *_pct(m.get("oh12")), kind=kind, quote=quote, note=note)
    return rows


def format_compare(rows):
    lines = ["{:<36} {:>10} {:>10} {:>10} {:>10}  {:<14} {}".format(
        "quantity", "truth", "p16", "p50", "p84", "kind", "what may be quoted")]
    for r in rows:
        num = lambda v: "{:>10.4g}".format(v) if v is not None else "{:>10}".format("-")
        lines.append("{:<36} {} {} {} {}  {:<14} {}".format(r["quantity"][:36], num(r["truth"]), num(r["p16"]),
                                                             num(r["p50"]), num(r["p84"]), str(r["kind"]), r["quote"]))
    return "\n".join(lines)


def print_compare(demo_dir, output_root=None):
    """Print ``compare`` for each demo target that has a run directory; exit code 1 if none has."""
    from markhor.config import load_settings
    demo_dir = Path(demo_dir)
    with open(str(demo_dir / "truth.json")) as fh:
        truth = json.load(fh)
    root = Path(output_root) if output_root else load_settings().output_root
    found = 0
    for name in ("demo_ifu", "demo_table"):
        rows = compare(root / name, truth) if (root / name).is_dir() else []
        if rows:                     # a folder with no products yet (a dry run made it) is not a run
            found += 1
            print("== {} ({})".format(name, root / name))
            print(format_compare(rows))
    if not found:
        print("no demo_ifu or demo_table run under {}: run the demo targets first".format(root))
    return 0 if found else 1


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def add_arguments(parser):
    parser.add_argument("--out", metavar="DIR", help="write the demo data, target files and truth.json here")
    parser.add_argument("--route", choices=("ifu", "table", "both"), default="both",
                        help="ifu: images + cube; table: photometry table + 1-D spectrum (default both)")
    parser.add_argument("--seed", type=int, default=0, help="noise seed (default 0)")
    parser.add_argument("--compare", metavar="DIR",
                        help="print recovered values next to the truth for the demo written to DIR")


def main(args):
    import sys
    if args.compare:
        return print_compare(args.compare)
    if not args.out:
        print("markhor demo: give --out DIR (to write the demo) or --compare DIR", file=sys.stderr)
        return 2
    out = Path(args.out).resolve()
    write_demo(out, route=args.route, seed=args.seed)
    print("markhor demo: wrote {}".format(out))
    for name in ("demo_ifu.yaml", "demo_table.yaml"):
        if (out / name).is_file():
            print("  markhor run {}".format(out / name))
    print("  truth: {}".format(out / "truth.json"))
    return 0
