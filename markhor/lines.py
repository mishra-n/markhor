"""Emission-line catalogue, air/vacuum conversion, MUSE LSF, line selection and masks.

Rest wavelengths are in VACUUM (the values the pre-markhor fitter used, spectrometry/
config.py LINE_DEFS). A line is placed on an observed spectrum with
``observed_wavelength``, which redshifts in vacuum and then converts to air when the
spectrum is in air -- so no vacuum/air offset is left for the fitted dz to absorb, as long
as the spectrum's medium is right (the CUBS cubes are vacuum despite CTYPE3 = AWAV; see
markhor.skymedium). Sky lines are air (``sky_in_medium``). ``vac_to_model`` /
``model_to_vac`` move between vacuum and bagpipes' (air) model frame.

Kept importable under Python 3.7.
"""

from collections import OrderedDict

import numpy as np

C_KMS = 299792.458

# name -> (vacuum rest wavelength [A], continuum group, kind)
LINES = OrderedDict([
    ("OII_3727",   (3727.09,  "OII",       "forbidden")),
    ("OII_3729",   (3729.88,  "OII",       "forbidden")),
    ("Heta",       (3836.47,  "Heta",      "balmer")),
    ("NeIII_3869", (3869.86,  "NeIII",     "forbidden")),
    ("Hzeta",      (3890.15,  "Hzeta",     "balmer")),
    ("NeIII_3968", (3968.59,  "NeIII",     "forbidden")),
    ("Hepsilon",   (3971.20,  "Hepsilon",  "balmer")),
    ("Hdelta",     (4102.892, "Hdelta",    "balmer")),
    ("Hgamma",     (4341.68,  "Hgamma",    "balmer")),
    ("Hbeta",      (4862.721, "Hbeta",     "balmer")),
    ("OIII_4960",  (4960.295, "OIII",      "forbidden")),
    ("OIII_5008",  (5008.239, "OIII",      "forbidden")),
    ("HeI_5877",   (5877.25,  "HeI",       "recombination")),
    ("OI_6302",    (6302.046, "OI",        "forbidden")),
    ("NII_6549",   (6549.86,  "HalphaNII", "forbidden")),
    ("Halpha",     (6564.61,  "HalphaNII", "balmer")),
    ("NII_6585",   (6585.28,  "HalphaNII", "forbidden")),
    ("SII_6718",   (6718.29,  "SII",       "forbidden")),
    ("SII_6732",   (6732.67,  "SII",       "forbidden")),
])

# Doublets whose ratio is fixed by atomic physics: (strong, weak, strong/weak flux ratio).
FIXED_DOUBLETS = [
    ("OIII_5008", "OIII_4960", 2.98),
    ("NII_6585", "NII_6549", 2.96),
    ("NeIII_3869", "NeIII_3968", 3.31),   # Galavis, Mendoza & Zeippen 1997
]

# Density-sensitive doublets: (numerator, denominator, (min, max) allowed flux ratio).
FREE_DOUBLETS = [
    ("OII_3729", "OII_3727", (0.35, 1.50)),
    ("SII_6718", "SII_6732", (0.44, 1.45)),
]

# Case B (T = 1e4 K, n_e = 100 cm^-3; Storey & Hummer 1995) flux relative to Hbeta.
CASE_B = OrderedDict([
    ("Halpha", 2.86),
    ("Hbeta", 1.0),
    ("Hgamma", 0.468),
    ("Hdelta", 0.259),
    ("Hepsilon", 0.159),
    ("Hzeta", 0.105),
    ("Heta", 0.0731),
])


def rest_wavelength(name):
    try:
        return LINES[name][0]
    except KeyError:
        raise KeyError("unknown line '{}' (known: {})".format(name, list(LINES)))


def group_of(name):
    return LINES[name][1]


def kind_of(name):
    return LINES[name][2]


# ---------------------------------------------------------------------------
# air <-> vacuum (Morton 2000 / VALD3, valid above 2000 A)
# ---------------------------------------------------------------------------

def vac_to_air(wave_vac):
    w = np.asarray(wave_vac, dtype=float)
    s2 = (1e4 / w) ** 2
    n = 1.0 + 0.0000834254 + 0.02406147 / (130.0 - s2) + 0.00015998 / (38.9 - s2)
    out = np.where(w > 2000.0, w / n, w)
    return out if out.ndim else float(out)


def air_to_vac(wave_air):
    w = np.asarray(wave_air, dtype=float)
    s2 = (1e4 / w) ** 2
    n = (1.0 + 0.00008336624212083 + 0.02408926869968 / (130.1065924522 - s2)
         + 0.0001599740894897 / (38.92568793293 - s2))
    out = np.where(w > 2000.0, w * n, w)
    return out if out.ndim else float(out)


# bagpipes' model frame. Its grids (BC03-MILES stellar, Cloudy nebular lines) are air
# wavelengths above 2000 A rest and vacuum below; bagpipes multiplies them by (1 + z) and
# resamples onto the wavelengths it is given. A spectrum is handed to bagpipes as
# (1 + z) x [its rest wavelength in the grid's medium], exact at the fitted (fixed) z.

def vac_to_model(wave_vac, z):
    """Observed vacuum wavelengths -> bagpipes' frame at redshift ``z``."""
    zp1 = 1.0 + float(z)
    out = np.asarray(vac_to_air(np.asarray(wave_vac, dtype=float) / zp1), dtype=float) * zp1
    return out if out.ndim else float(out)


def model_to_vac(wave_model, z):
    """bagpipes' frame at redshift ``z`` -> observed vacuum wavelengths."""
    zp1 = 1.0 + float(z)
    out = np.asarray(air_to_vac(np.asarray(wave_model, dtype=float) / zp1), dtype=float) * zp1
    return out if out.ndim else float(out)


def observed_wavelength(name_or_wave, z, medium="air"):
    """Observed wavelength of a line (name or vacuum rest wavelength) at redshift z."""
    lam = rest_wavelength(name_or_wave) if isinstance(name_or_wave, str) else name_or_wave
    lam_obs_vac = np.asarray(lam, dtype=float) * (1.0 + z)
    if medium == "air":
        return vac_to_air(lam_obs_vac)
    if medium == "vacuum":
        return lam_obs_vac if lam_obs_vac.ndim else float(lam_obs_vac)
    raise ValueError("medium must be 'air' or 'vacuum'")


# ---------------------------------------------------------------------------
# MUSE line-spread function
# ---------------------------------------------------------------------------

def lsf_sigma(wave, lsf="muse_udf"):
    """LSF Gaussian sigma [A] at observed wavelength ``wave`` [A].

    muse_udf: FWHM = 5.866e-8 lam^2 - 9.187e-4 lam + 6.04 (Bacon et al. 2017), the
    polynomial the pre-markhor fitter used (spectrometry/utils.py get_sigma).
    fwhm_poly:c0,c1[,c2...]: FWHM = sum_k c_k (lam/1000 - 7)^k, a slit spectrum's LSF measured
    on its sky lines (markhor.slitspec; a string, so it round-trips through chain.npz).
    """
    wave = np.asarray(wave, dtype=float)
    if lsf == "muse_udf":
        return (5.866e-8 * wave ** 2 - 9.187e-4 * wave + 6.04) / 2.355
    if isinstance(lsf, str) and lsf.startswith("fwhm_poly:"):
        coefs = [float(c) for c in lsf[len("fwhm_poly:"):].split(",")]
        x = wave / 1000.0 - 7.0
        fwhm = sum(c * x ** k for k, c in enumerate(coefs))
        return np.maximum(fwhm, 0.1) / 2.3548
    raise ValueError("unknown LSF '{}'".format(lsf))


# ---------------------------------------------------------------------------
# pixel masks
# ---------------------------------------------------------------------------

def valid_pixels(flux, err):
    """Usable pixels: finite, positive error, and flux != 0 (MUSE blanks the AO notch to 0)."""
    flux = np.asarray(flux, dtype=float)
    err = np.asarray(err, dtype=float)
    return np.isfinite(flux) & np.isfinite(err) & (err > 0) & (flux != 0)


def notch_mask(wave, notch, margin=0.0):
    """True inside the (margin-widened) AO notch."""
    wave = np.asarray(wave, dtype=float)
    if not notch:
        return np.zeros(wave.shape, dtype=bool)
    return (wave >= notch[0] - margin) & (wave <= notch[1] + margin)


def sky_in_medium(sky_lines, medium):
    """Sky lines given in air (``lines.sky_lines``) as wavelengths of a ``medium`` spectrum."""
    w = [float(s) for s in (sky_lines or [])]
    if medium == "air":
        return w
    if medium == "vacuum":
        return [float(x) for x in np.atleast_1d(air_to_vac(w))] if w else []
    raise ValueError("medium must be 'air' or 'vacuum'")


def sky_mask(wave, sky_lines, half_width):
    """True within ``half_width`` A of any sky line (observed wavelengths)."""
    wave = np.asarray(wave, dtype=float)
    out = np.zeros(wave.shape, dtype=bool)
    for s in sky_lines or []:
        out |= np.abs(wave - s) <= half_width
    return out


def emission_mask(wave, z, medium="air", half_width=12.0, names=None):
    """True within ``half_width`` A of any catalogue line (all of them by default)."""
    wave = np.asarray(wave, dtype=float)
    out = np.zeros(wave.shape, dtype=bool)
    for name in (names or list(LINES)):
        out |= np.abs(wave - observed_wavelength(name, z, medium)) <= half_width
    return out


# ---------------------------------------------------------------------------
# line selection
# ---------------------------------------------------------------------------

def select_lines(wave, flux, err, z, medium="air", candidates=None, exclude=(),
                 notch=None, notch_margin=10.0, sky_lines=(), sky_half_width=10.0,
                 edge_margin=20.0, min_valid_frac=0.8, core_half_width=5.0):
    """Choose the lines a spectrum can constrain.

    Returns ``(fit, dropped)``: the fittable line names sorted by wavelength, and
    ``{name: reason}`` for every candidate that was not kept.
    """
    wave = np.asarray(wave, dtype=float)
    good = valid_pixels(flux, err)
    if not good.any():
        raise ValueError("spectrum has no valid pixels")
    lo, hi = wave[good].min(), wave[good].max()
    candidates = list(LINES) if candidates is None else list(candidates)

    fit, dropped = [], OrderedDict()
    for name in candidates:
        lam = observed_wavelength(name, z, medium)
        if name in exclude:
            dropped[name] = "excluded in config"
        elif lam < lo + edge_margin or lam > hi - edge_margin:
            dropped[name] = "outside coverage ({:.0f} A not in {:.0f}-{:.0f})".format(lam, lo, hi)
        elif notch and notch[0] - notch_margin <= lam <= notch[1] + notch_margin:
            dropped[name] = "in AO notch ({:.0f} A)".format(lam)
        else:
            near_sky = [s for s in (sky_lines or []) if abs(lam - s) <= sky_half_width]
            core = np.abs(wave - lam) <= core_half_width
            frac = good[core].mean() if core.any() else 0.0
            if near_sky:
                dropped[name] = "on sky line {:.1f} A ({:.1f} A)".format(near_sky[0], lam)
            elif frac < min_valid_frac:
                dropped[name] = "only {:.0%} valid pixels in the line core".format(frac)
            else:
                fit.append(name)
    fit.sort(key=rest_wavelength)
    return fit, dropped


class SpectrumProps(object):
    """What the line fit takes from the spectrum: wavelength medium, LSF and notch. A MUSE
    spectrum takes them from cfg.muse; a slit spectrum (header SPECSRC = slit) from its header."""

    def __init__(self, medium, lsf, notch):
        self.medium, self.lsf, self.notch = medium, lsf, notch

    def __repr__(self):
        return "SpectrumProps({}, {}, {})".format(self.medium, self.lsf, self.notch)


def spectrum_props(cfg, header=None):
    header = header or {}
    if str(header.get("SPECSRC", "")).strip() == "slit":
        medium = {"air": "air", "vac": "vacuum"}[str(header["AIRORVAC"]).strip()]
        return SpectrumProps(medium, str(header["LSF"]).strip(), None)
    return SpectrumProps(cfg.muse.wave_medium, cfg.muse.lsf, cfg.muse.notch)


def selection_from_config(cfg, wave, flux, err, props=None):
    """Apply ``select_lines`` with the target's `lines` and `muse` settings (or the spectrum's
    own medium and notch: ``props``, spectrum_props).

    With ``lines.fit`` set to an explicit list, the list is used as given (after a
    coverage check that only warns via the ``dropped`` dict).
    """
    lines_cfg = cfg.lines
    props = props or spectrum_props(cfg)
    kwargs = dict(
        z=cfg.z, medium=props.medium,
        exclude=list(lines_cfg.exclude or []),
        notch=props.notch, notch_margin=lines_cfg.notch_margin,
        sky_lines=sky_in_medium(lines_cfg.sky_lines, props.medium),
        sky_half_width=lines_cfg.sky_half_width,
        edge_margin=lines_cfg.edge_margin,
    )
    if lines_cfg.fit == "auto":
        return select_lines(wave, flux, err, candidates=list(lines_cfg.candidates), **kwargs)
    explicit = list(lines_cfg.fit)
    for name in explicit:
        rest_wavelength(name)
    _, dropped = select_lines(wave, flux, err, candidates=explicit, **kwargs)
    warnings = OrderedDict((k, "requested explicitly, but " + v) for k, v in dropped.items())
    return sorted(explicit, key=rest_wavelength), warnings
