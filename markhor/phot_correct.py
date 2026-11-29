"""Per-band calibration terms and predicted emission lines for the phot_correct stage.

Calibration terms (band keys; every one a no-op at its default, and phot_bagpipes.csv gains
their columns only when some band sets one). They multiply the dereddened flux before the
emission-line correction, as the magnitude term ``cal_mag`` (flux x 10^(-0.4 cal_mag)):

    flux_scale_mag      additive convention term in mag (e.g. Legacy catalogue scale, IMACS local ZP)
    aperture_ee_arcsec  the band's zero point refers to an aperture of this radius (HSC: 12 px,
                        2.016"): the total flux is put on that convention, flux x EE(r), EE of the
                        band PSF the forward model used for this target (the per-target PSF when
                        phot_raw.csv's fwd_note says so; a stretched Legacy PSF at r / stretch)
    crnl                WFC3/IR count-rate non-linearity (Riess, Narayan & Calamida 2019): a source
                        at count rate CR is measured low by beta log10(CR_std / CR), so the flux
                        is x (1 + deficit); see ``crnl_deficit``
    zp_sys_mag          zero-point uncertainty [mag], added to the error in quadrature (as is the
                        CRNL's sys_frac)

Predicted lines (``phot_correct.lines_outside_muse: predict``; campaign test T8, proposal D6).
phot_correct removes only the lines linefit measured (finite EW in linefit/ews.csv). Every other
line of ``PRED_LINES`` -- beyond the spectrum's range, dropped by linefit (sky line, telluric, no
valid pixels, excluded in config) or never in its list -- is predicted from the measured ones
(``predict``): Case B for H I / He I (pyneb, T = 1e4 K, n_e = 100), T8's empirical MUSE-dwarf ratios
for the metal lines, Calzetti dust between a line and its anchor from the Balmer decrement
(Halpha and Hbeta at linefit S/N >= 3; else none, Case B: T8 found the SED route not supported by
the measured decrements). Line fluxes are put on the photometric scale with ``spectrum_scale``
(the median over the measured lines of EW x the photometric continuum / line flux), so relative
slit spectra work as MUSE ones do. A suppressed Halpha (Hbeta S/N >= 5, Halpha S/N < 3,
Halpha/Hbeta < 2: the MUSE red edge in telluric H2O) adds its Case-B deficit.

Kept importable under Python 3.7.
"""

import re

import numpy as np

LN10_OVER_2P5 = 0.4 * np.log(10.0)
C_AA = 2.99792458e18          # Angstrom / s
UJY = 1e29                    # erg/s/cm2/Hz -> uJy

try:  # numpy >= 2 renamed trapz
    _trapz = np.trapezoid
except AttributeError:  # pragma: no cover
    _trapz = np.trapz


# ---------------------------------------------------------------------------
# calibration terms
# ---------------------------------------------------------------------------

# Band keys of the calibration terms and their (no-op) defaults. Not in config.BAND_DEFAULTS, so
# a band that sets none of them hashes as before.
CAL_DEFAULTS = {"flux_scale_mag": 0.0, "zp_sys_mag": 0.0, "aperture_ee_arcsec": None, "crnl": None}
# crnl: a mapping; log_cr_std is required (log10 e-/s of the zero-point standards: F160W 4.8, F140W 4.9).
# The count rate is 10^(-0.4 (m - zp)), m = mag_ab of ref_band minus colour (ref_band null: the
# band's own mag_ab), zp the band's zp unless given. sys_frac of the flux is added to the error.
CRNL_DEFAULTS = {"beta": 0.0075, "log_cr_std": None, "ref_band": None, "colour": 0.0, "zp": None,
                 "sys_frac": 0.005}
CAL_COLUMNS = ["cal_flux_scale_mag", "cal_ee", "cal_ee_mag", "cal_ee_psf", "cal_crnl_deficit",
               "cal_crnl_mag", "cal_crnl_sys_frac", "cal_zp_sys_mag", "cal_mag", "cal_mag_err"]
PER_TARGET_NOTE = re.compile(r"(?<!no )per-target band PSF")   # imgfwd's fwd_note when it used band_psf/per_target
                                                               # (not its fallback note "no per-target band PSF: the field's")
STRETCH_NOTE = re.compile(r"band PSF stretched x([0-9.]+)")


def band_cal(band):
    """{key: value} of a band's calibration keys, defaults filled in."""
    return {k: (band.get(k, d) if band.get(k, d) is not None else d) for k, d in CAL_DEFAULTS.items()}


def crnl_spec(value):
    """The crnl mapping with defaults, or None."""
    if value is None or value is False:
        return None
    spec = dict(CRNL_DEFAULTS)
    spec.update(value.to_dict() if hasattr(value, "to_dict") else dict(value))
    unknown = set(spec) - set(CRNL_DEFAULTS)
    if unknown:
        raise ValueError("crnl has unknown keys {} (allowed {})".format(sorted(unknown), sorted(CRNL_DEFAULTS)))
    if spec["log_cr_std"] is None:
        raise ValueError("crnl needs log_cr_std (log10 count rate of the zero-point standards)")
    return spec


def calibration_active(cfg, keys):
    """True when any of the bands ``keys`` sets a calibration term."""
    for k in keys:
        c = band_cal(cfg.band(k))
        if (c["flux_scale_mag"] != 0 or c["zp_sys_mag"] != 0 or c["aperture_ee_arcsec"] is not None
                or crnl_spec(c["crnl"]) is not None):
            return True
    return False


def ee_from_npz(path, r_arcsec):
    """EE(r) of a band-PSF npz (bandpsf schema): the stored curve (ee_radii, ee) interpolated
    linearly at r when it has one, else the oversampled ``psf`` summed within r (pixel
    ``scale_os``, or ``scale``) over its whole sum. As T1's t1_lib.ee_from_npz."""
    with np.load(str(path), allow_pickle=False) as z:
        if "ee_radii" in z.files:
            return float(np.interp(r_arcsec, z["ee_radii"], z["ee"]))
        psf = z["psf"]
        s = float(z["scale_os"]) if "scale_os" in z.files else float(z["scale"])
    h = psf.shape[0] // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    return float(psf[np.hypot(xx, yy) * s <= r_arcsec].sum() / psf.sum())


def psf_used(cfg, settings, key, row):
    """(path, stretch, label) of the band PSF the photometry used for this band: the per-target
    npz when phot_raw.csv's fwd_note says so, else the field's; stretch from its 'band PSF
    stretched xW' note (1 without)."""
    from markhor import optional
    bandpsf = optional.require("markhor.bandpsf", "a band's aperture_ee_arcsec")
    note = str(row.get("fwd_note", "") if hasattr(row, "get") else "")
    if note == "nan":
        note = ""
    stretch = 1.0
    m = STRETCH_NOTE.search(note)
    if m:
        w = row.get("fwd_psf_stretch") if hasattr(row, "get") else None
        stretch = float(w) if w is not None and np.isfinite(float(w)) else float(m.group(1))
    if PER_TARGET_NOTE.search(note):
        p = bandpsf.out_dir(cfg.target.field, settings) / "per_target" / key / "{}.npz".format(cfg.name)
        return p, stretch, "per-target"
    return bandpsf.band_path(cfg.target.field, settings, key), stretch, "field"


def crnl_deficit(spec, mag, zp_band):
    """(deficit, log10 count rate): beta log10(CR_std / CR), CR = 10^(-0.4 (mag - colour - zp))."""
    zp = spec["zp"] if spec["zp"] is not None else zp_band
    if zp is None:
        raise ValueError("crnl needs zp (the band has none)")
    m = float(mag) - float(spec["colour"])
    log_cr = -0.4 * (m - float(zp))
    return float(spec["beta"]) * (float(spec["log_cr_std"]) - log_cr), log_cr


def calibration(cfg, settings, table, log):
    """{column: array} of the calibration terms for the rows of ``table`` (phot_raw.csv): the
    CAL_COLUMNS. cal_mag is added to the magnitudes (flux x 10^(-0.4 cal_mag)); cal_mag_err is
    the quadrature sum of zp_sys_mag and the CRNL sys_frac (as mag)."""
    n = len(table)
    out = {c: np.zeros(n) for c in CAL_COLUMNS}
    out["cal_ee"] = np.full(n, np.nan)
    out["cal_ee_psf"] = np.array([""] * n, dtype=object)
    rows = table.to_dict("records")
    mags = dict(zip(table["band"], table["mag_ab"])) if "mag_ab" in table.columns else {}
    for i, (key, row) in enumerate(zip(table["band"], rows)):
        band = cfg.band(key)
        c = band_cal(band)
        out["cal_flux_scale_mag"][i] = float(c["flux_scale_mag"])
        out["cal_zp_sys_mag"][i] = float(c["zp_sys_mag"])
        if c["aperture_ee_arcsec"] is not None:
            r = float(c["aperture_ee_arcsec"])
            path, stretch, what = psf_used(cfg, settings, key, row)
            if not path.is_file():
                raise FileNotFoundError("{}: aperture_ee_arcsec needs the {} band PSF {}".format(key, what, path))
            ee = ee_from_npz(path, r / stretch)
            out["cal_ee"][i] = ee
            out["cal_ee_mag"][i] = -2.5 * np.log10(ee)
            out["cal_ee_psf"][i] = "{} {}{}".format(what, path.name,
                                                    "" if stretch == 1.0 else " stretched x{:.4f}".format(stretch))
            log.info("%-11s EE(%.3f\") = %.5f of the %s band PSF%s: %+.4f mag", key, r, ee, what,
                     "" if stretch == 1.0 else " (stretched x{:.4f})".format(stretch), out["cal_ee_mag"][i])
        spec = crnl_spec(c["crnl"])
        if spec is not None:
            ref = spec["ref_band"] or key
            if ref not in mags:
                raise ValueError("{}: crnl ref_band {} is not a band of phot_raw.csv".format(key, ref))
            if np.isfinite(mags[ref]):
                d, log_cr = crnl_deficit(spec, mags[ref], band.get("zp"))
                out["cal_crnl_deficit"][i] = d
                out["cal_crnl_mag"][i] = -2.5 * np.log10(1.0 + d)
                log.info("%-11s CRNL: %s mag %.3f -> log10 CR %.3f, %.3f dex below the standards: flux x %.5f",
                         key, ref, mags[ref], log_cr, float(spec["log_cr_std"]) - log_cr, 1.0 + d)
            else:
                log.warning("%s: no CRNL term (%s has no magnitude)", key, ref)
            out["cal_crnl_sys_frac"][i] = float(spec["sys_frac"])
    out["cal_mag"] = out["cal_flux_scale_mag"] + out["cal_ee_mag"] + out["cal_crnl_mag"]
    out["cal_mag_err"] = np.hypot(out["cal_zp_sys_mag"], out["cal_crnl_sys_frac"] / LN10_OVER_2P5)
    return out


# ---------------------------------------------------------------------------
# predicted lines
# ---------------------------------------------------------------------------

# Vacuum rest wavelengths (T8's list: every line markhor fits, plus the ones it never does).
PRED_LINES = [
    ("OII_3727", 3727.09), ("OII_3729", 3729.88), ("Heta", 3836.47), ("NeIII_3869", 3869.86),
    ("Hzeta", 3890.15), ("HeI_3889", 3889.75), ("NeIII_3968", 3968.59), ("Hepsilon", 3971.20),
    ("Hdelta", 4102.892), ("Hgamma", 4341.68), ("HeI_4473", 4472.73), ("Hbeta", 4862.721),
    ("OIII_4960", 4960.295), ("OIII_5008", 5008.239), ("HeI_5877", 5877.25), ("OI_6302", 6302.046),
    ("OI_6365", 6365.535), ("NII_6549", 6549.86), ("Halpha", 6564.61), ("NII_6585", 6585.28),
    ("HeI_6680", 6679.99), ("SII_6718", 6718.29), ("SII_6732", 6732.67), ("HeI_7067", 7067.14),
    ("ArIII_7137", 7137.77), ("OII_7322", 7321.94), ("OII_7332", 7332.21), ("SIII_9071", 9071.1),
    ("SIII_9533", 9533.2), ("Paepsilon", 9548.6), ("Padelta", 10052.1), ("HeI_10833", 10833.3),
    ("Pagamma", 10941.1), ("Pabeta", 12821.6), ("Paalpha", 18756.1), ("Brdelta", 19450.9),
    ("Brgamma", 21661.2),
]
PRED_WAVE = dict(PRED_LINES)
# Case B flux / Hbeta, T = 1e4 K, n_e = 100 (pyneb 1.1.17: Storey & Hummer 1995 for H I; Porter et
# al. 2012/13 for He I at y+ = 0.085), as T8's t8_common.case_b_ratios.
CASE_B = {
    "Halpha": 2.8632, "Hbeta": 1.0, "Hgamma": 0.46834, "Hdelta": 0.25895, "Hepsilon": 0.15903,
    "Hzeta": 0.10502, "Heta": 0.073126, "Paepsilon": 0.036567, "Padelta": 0.055457,
    "Pagamma": 0.090445, "Pabeta": 0.16324, "Paalpha": 0.33862, "Brdelta": 0.018259,
    "Brgamma": 0.027814, "HeI_3889": 0.096392, "HeI_4473": 0.042091, "HeI_5877": 0.11612,
    "HeI_6680": 0.033006, "HeI_7067": 0.020497,
}
# Medians of T8's ratio priors (T8/tables/line_ratio_priors.json 'adopted': observed ratios of the
# 216 production MUSE dwarfs; t8_common.DEFAULT_PRIORS for the literature ones, intrinsic).
RATIOS = {
    "OII_over_Hbeta": 2.6408233860968906,
    "OIII5008_over_Hbeta": 2.5540453368889158,
    "NeIII3869_over_OIII5008": 0.09913263870885039,
    "NII6585_over_Halpha": 0.054120191273413706,
    "SII_over_Halpha": 0.24006829570823354,
    "SII6718_over_SII6732": 1.06,
    "OI6302_over_Halpha": 0.04689414163414336,
    "ArIII7137_over_Hbeta": 0.10,
    "OII7325_over_Hbeta": 0.03,
    "SIII_over_SII": 1.0,
    "HeI10833_over_Hbeta": 0.30,
}
MIN_SNR_DECREMENT = 3.0        # the sfr stage's min_snr_decrement, on linefit S/N
MIN_SNR_SCALE = 3.0            # lines that set spectrum_scale: line S/N and
MIN_CONT_SNR = 3.0             # the S/N of the continuum under them (continuum_snr)
SUSPECT_SNR_GOOD = 5.0         # Halpha suspect: Hbeta S/N >= 5, Halpha S/N < 3 and
SUSPECT_RATIO = 2.0            # Halpha/Hbeta < 2.0 (Case B 2.86 - 30%)
EBV_MAX = 1.5


def calzetti_k(wave):
    from markhor.sfr import calzetti_k as k
    return k(wave)


def line_ujy(filt, wave_obs, flux):
    """Band-averaged f_nu [uJy] that lines of ``flux`` [erg/s/cm2 on the photometric scale] at
    ``wave_obs`` add (photon counting): sum F T lam / (c int T/lam dlam), as
    markhor.photometry.line_flux_ratio."""
    wave_obs = np.asarray(wave_obs, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if wave_obs.size == 0:
        return 0.0
    norm = C_AA * float(_trapz(filt.trans / filt.wave, filt.wave))
    return float(np.sum(flux * filt.at(wave_obs) * wave_obs)) / norm * UJY


def photometric_continuum(pivots, fnu_ujy):
    """f_lambda(lam) [erg/s/cm2/A] through the bands (pivot, f_nu): log f_lambda linear in
    log lam between them, the nearest band's value beyond them; its ``range`` attribute is the
    (bluest, reddest) pivot. None without a band."""
    p = np.asarray(pivots, dtype=float)
    f = np.asarray(fnu_ujy, dtype=float)
    if p.size == 0:
        return None
    order = np.argsort(p)
    p, f = p[order], f[order]
    logf = np.log10(f * 1e-29 * C_AA / p ** 2)
    logp = np.log10(p)

    def at(lam):
        return 10.0 ** np.interp(np.log10(np.asarray(lam, dtype=float)), logp, logf)
    at.range = (float(p[0]), float(p[-1]))
    return at


def continuum_snr(ews):
    """S/N of the spectrum's continuum under each line of ews.csv: the EW's relative error
    beyond the line flux's, 1 / sqrt((dEW/EW)^2 - (dF/F)^2) (inf without the error columns)."""
    cols = ("ew_obs_err_lo", "ew_obs_err_hi", "flux_err_lo", "flux_err_hi")
    if not all(c in ews.columns for c in cols + ("flux",)):
        return np.full(len(ews), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        ew_rel = 0.5 * (ews["ew_obs_err_lo"].values + ews["ew_obs_err_hi"].values) / ews["ew_obs"].values
        f_rel = 0.5 * (ews["flux_err_lo"].values + ews["flux_err_hi"].values) / ews["flux"].values
        return 1.0 / np.sqrt(np.clip(ew_rel ** 2 - f_rel ** 2, 1e-12, None))


def spectrum_scale(ews, continuum, absolute=True):
    """(scale, n, how): the photometric flux of a unit spectrum line flux, the median of
    EW x continuum(lam) / flux over the measured lines with line S/N >= MIN_SNR_SCALE and
    continuum S/N >= MIN_CONT_SNR (the EW of a line on an undetected continuum says nothing of
    the scale: 4-10x off in T8's line-dominated dwarfs) and between the continuum's bands
    (no extrapolation). Without such a line: 1 for a flux-
    calibrated spectrum (``absolute``: MUSE; T8's bagpipes calibration is 1.6 at the median, so
    the prediction is then low), else nan. (nan, 0, ...) without a flux column."""
    if "flux" not in ews.columns:
        return float("nan"), 0, "no line fluxes"
    ew, fl, w = (ews[c].values.astype(float) for c in ("ew_obs", "flux", "wave_obs"))
    snr = ews["snr"].values.astype(float) if "snr" in ews.columns else np.full(len(ews), np.inf)
    ok = np.isfinite(ew) & np.isfinite(fl) & np.isfinite(w) & (ew > 0) & (fl > 0)
    lo, hi = getattr(continuum, "range", (-np.inf, np.inf))
    use = ok & (snr >= MIN_SNR_SCALE) & (continuum_snr(ews) >= MIN_CONT_SNR) & (w >= lo) & (w <= hi)
    if use.any():
        return (float(np.median(ew[use] * continuum(w[use]) / fl[use])), int(use.sum()),
                "EW x photometric continuum / flux, {} lines".format(int(use.sum())))
    if absolute:
        return 1.0, 0, "1 (no line with S/N >= {:.0f} on a continuum of S/N >= {:.0f} within the bands): " \
            "the spectrum's fluxes".format(MIN_SNR_SCALE, MIN_CONT_SNR)
    return float("nan"), 0, "none (relative spectrum, no line with S/N >= {:.0f} on a continuum of S/N >= {:.0f} " \
        "within the bands)".format(MIN_SNR_SCALE, MIN_CONT_SNR)


def predict(z, ews, continuum, medium="air", absolute=True, ebv=None):
    """The lines phot_correct does not correct, predicted from the measured ones.

    ``ews`` is linefit/ews.csv (DataFrame), ``continuum`` the photometric f_lambda(lam)
    (``photometric_continuum``), ``absolute`` whether the spectrum is flux-calibrated
    (``spectrum_scale``), ``ebv`` an E(B-V)_gas to use instead of the decrement's (tests).
    Returns a dict: ``lines`` {name: (observed wavelength, flux on the photometric scale
    [erg/s/cm2])} of every PRED_LINES line without a finite EW in ews.csv,
    plus 'Halpha_deficit' for a suppressed Halpha; ``anchor``, ``ebv``, ``dust``, ``scale``,
    ``notes``; ``lines`` is empty (and ``anchor`` None) when nothing can be predicted.
    """
    from markhor.lines import vac_to_air
    notes = []
    k = {n: float(calzetti_k(w)) for n, w in PRED_LINES}
    ka, kb = k["Halpha"], k["Hbeta"]
    good = np.isfinite(ews["wave_obs"].values.astype(float))
    corrected = set(ews.loc[good & np.isfinite(ews["ew_obs"].values.astype(float)), "line"])
    scale, n_scale, how = spectrum_scale(ews, continuum, absolute)
    out = {"lines": {}, "anchor": None, "ebv": 0.0, "dust": "none", "scale": scale,
           "n_scale": n_scale, "scale_how": how, "notes": notes}
    if "flux" in ews.columns and not np.isfinite(scale):
        notes.append("spectrum scale " + how + ": nothing predicted")
        return out
    F, snr = {}, {}
    for r in ews[good].itertuples():
        if r.line not in PRED_WAVE:
            continue
        snr[r.line] = float(getattr(r, "snr", np.nan))
        fl = float(getattr(r, "flux", np.nan))
        ew = float(r.ew_obs)
        if "flux" in ews.columns:
            if np.isfinite(fl):
                F[r.line] = scale * fl
        elif np.isfinite(ew):
            F[r.line] = ew * float(continuum(r.wave_obs))     # no flux column: EW x continuum
    sn_ha, sn_hb = snr.get("Halpha", np.nan), snr.get("Hbeta", np.nan)
    ha, hb = F.get("Halpha"), F.get("Hbeta")
    # dust from the Balmer decrement, else none (Case B)
    if ebv is not None:
        ebv = float(ebv)
        out["dust"] = "given"
    elif ha is not None and hb is not None and sn_ha >= MIN_SNR_DECREMENT and sn_hb >= MIN_SNR_DECREMENT \
            and ha > 0 and hb > 0:
        ebv = float(np.clip(2.5 / (kb - ka) * np.log10(ha / hb / CASE_B["Halpha"]), 0.0, EBV_MAX))
        out["dust"] = "balmer decrement (Ha S/N {:.1f}, Hb S/N {:.1f})".format(sn_ha, sn_hb)
    else:
        ebv = 0.0
        out["dust"] = "none (Case B: no Balmer decrement at S/N >= {:.0f})".format(MIN_SNR_DECREMENT)
    out["ebv"] = ebv

    def dust(name, ref):
        return 10.0 ** (-0.4 * ebv * (k[name] - k[ref]))

    # anchor: Halpha (S/N >= 3, or not weaker than Hbeta), else Hbeta; else [OIII] or [OII]
    if ha is not None and hb is not None:
        anchor = "Halpha" if (sn_ha >= MIN_SNR_DECREMENT or not sn_hb > sn_ha) else "Hbeta"
    elif hb is not None:
        anchor = "Hbeta"
    elif ha is not None:
        anchor = "Halpha"
    elif "OIII_5008" in F:
        anchor = "Hbeta"
        hb = F["OIII_5008"] / RATIOS["OIII5008_over_Hbeta"]
        notes.append("no Balmer line measured: Hbeta = [OIII]5008 / {:.2f}".format(RATIOS["OIII5008_over_Hbeta"]))
    elif "OII_3727" in F or "OII_3729" in F:
        anchor = "Hbeta"
        o2 = F.get("OII_3727", 0.0) + F.get("OII_3729", 0.0)
        hb = o2 / RATIOS["OII_over_Hbeta"]
        notes.append("no Balmer line measured: Hbeta = [OII] / {:.2f}".format(RATIOS["OII_over_Hbeta"]))
    else:
        notes.append("no Balmer, [OIII] or [OII] line measured: nothing predicted")
        return out
    if anchor == "Hbeta" and hb is not None and not hb > 0:
        notes.append("Hbeta flux not positive: nothing predicted")
        return out
    if anchor == "Halpha" and not ha > 0:
        notes.append("Halpha flux not positive: nothing predicted")
        return out
    deficit = 0.0
    if ha is not None and hb is not None and hb > 0 and sn_hb >= SUSPECT_SNR_GOOD \
            and sn_ha < MIN_SNR_DECREMENT and ha / hb < SUSPECT_RATIO:
        ha_pred = hb * CASE_B["Halpha"] * dust("Halpha", "Hbeta")
        deficit = max(ha_pred - ha, 0.0)
        notes.append("Halpha suppressed: Halpha/Hbeta = {:.2f} (S/N {:.1f}) vs Case B {:.2f}: the Case-B "
                     "deficit is predicted and Halpha-tied lines use the Case-B Halpha".format(
                         ha / hb, sn_ha, CASE_B["Halpha"]))
        ha = ha_pred
        anchor = "Hbeta"
    if hb is None:
        hb = ha / CASE_B["Halpha"] * dust("Hbeta", "Halpha")
    if ha is None:
        ha = hb * CASE_B["Halpha"] * dust("Halpha", "Hbeta")
    A = ha if anchor == "Halpha" else hb
    cb_anchor = CASE_B[anchor]

    def hi_line(name, ratio):
        return A * ratio / cb_anchor * dust(name, anchor)

    P = {}
    for name in CASE_B:
        P[name] = hi_line(name, CASE_B[name])
    P["Halpha"], P["Hbeta"] = ha, hb
    P["HeI_10833"] = hi_line("HeI_10833", 1.0) * RATIOS["HeI10833_over_Hbeta"]
    o3 = F.get("OIII_5008", hb * RATIOS["OIII5008_over_Hbeta"])
    P["OIII_5008"], P["OIII_4960"] = o3, o3 / 2.98
    o2 = hb * RATIOS["OII_over_Hbeta"]
    if "OII_3727" in F and "OII_3729" not in F:
        o2 = F["OII_3727"] * 2.3
    elif "OII_3729" in F and "OII_3727" not in F:
        o2 = F["OII_3729"] * 2.3 / 1.3
    P["OII_3727"], P["OII_3729"] = o2 / 2.3, o2 * 1.3 / 2.3
    ne3 = F.get("NeIII_3869", o3 * RATIOS["NeIII3869_over_OIII5008"])
    P["NeIII_3869"], P["NeIII_3968"] = ne3, ne3 / 3.31
    if "NII_6585" in F:
        n2 = F["NII_6585"]
    elif "NII_6549" in F:
        n2 = F["NII_6549"] * 2.96
    else:
        n2 = ha * RATIOS["NII6585_over_Halpha"]
    P["NII_6585"], P["NII_6549"] = n2, n2 / 2.96
    sr = RATIOS["SII6718_over_SII6732"]
    if "SII_6718" in F and "SII_6732" in F:
        s2 = F["SII_6718"] + F["SII_6732"]
    elif "SII_6718" in F:
        s2 = F["SII_6718"] * (1.0 + 1.0 / sr)
    elif "SII_6732" in F:
        s2 = F["SII_6732"] * (1.0 + sr)
    else:
        s2 = ha * RATIOS["SII_over_Halpha"]
    P["SII_6718"], P["SII_6732"] = s2 * sr / (1.0 + sr), s2 / (1.0 + sr)
    o1 = F.get("OI_6302", ha * RATIOS["OI6302_over_Halpha"])
    P["OI_6302"], P["OI_6365"] = o1, o1 / 3.05
    P["ArIII_7137"] = hb * RATIOS["ArIII7137_over_Hbeta"] * dust("ArIII_7137", "Hbeta")
    o2r = hb * RATIOS["OII7325_over_Hbeta"]
    P["OII_7322"] = 0.55 * o2r * dust("OII_7322", "Hbeta")
    P["OII_7332"] = 0.45 * o2r * dust("OII_7332", "Hbeta")
    s3 = s2 * RATIOS["SIII_over_SII"]
    ks2 = 0.5 * (k["SII_6718"] + k["SII_6732"])
    P["SIII_9071"] = s3 / 3.47 * 10.0 ** (-0.4 * ebv * (k["SIII_9071"] - ks2))
    P["SIII_9533"] = s3 * 2.47 / 3.47 * 10.0 ** (-0.4 * ebv * (k["SIII_9533"] - ks2))

    def obs(name):
        lam = PRED_WAVE[name] * (1.0 + z)
        return float(vac_to_air(lam)) if medium != "vacuum" else float(lam)

    for name, _ in PRED_LINES:
        if name not in corrected:
            out["lines"][name] = (obs(name), float(P[name]))
    if deficit > 0:
        out["lines"]["Halpha_deficit"] = (obs("Halpha"), float(deficit))
    out["anchor"] = anchor
    return out
