"""The data bagpipes fits, and the bagpipes plumbing shared by sed_fit and sed_products.

sed_fit describes its inputs in fit_settings.json (``settings_from_config``) and builds the
galaxy from that description (``load_fit_data`` -> ``make_galaxy``). sed_products rebuilds
the galaxy from the same file through the same functions, and checks the result against the
recorded ``data_sha1``, so the reattached posterior always sees exactly the fitted data.

Photometry (``bagpipes.photometry``, recorded as ``photometry_mode`` with the
``photometry_columns`` read), for the SED bands of phot_correct/phot_bagpipes.csv, converted
to f_lambda at each band's pivot wavelength ('ergscma'):

    mag   mag_final +- mag_final_err (AB). Every band needs a positive flux.
    flux  fnu_final_ujy +- fnu_final_ujy_err (signed uJy), f_lambda = f_nu c / pivot^2.
          Any finite flux with a positive error is fitted (bagpipes' likelihood is Gaussian
          in flux), so a non-detection enters as its measured flux +- error; bands below
          S/N 2 are reported with a warning.

For positive fluxes the two give the same f_lambda to rounding. A fit_settings.json
without ``photometry_mode`` predates it and is read as mag.

Spectrum: spectrum/spectrum_1d.fits, processed in the pre-markhor order
(``*_testBagpipes.py:260-290``) so that ``wave_range`` is in vacuum:

    cube medium -> vacuum, ERR x err_scale, wave_range cut, emission-line mask,
    sky-line mask, AO-notch mask, drop non-finite / zero-flux / non-positive-error pixels,
    vacuum -> bagpipes' model frame

Every mask is recorded as data (line list, sky and notch wavelengths in vacuum), so
fit_settings.json alone defines the fitted pixels.

bagpipes' model grids are air wavelengths (BC03-MILES, Cloudy; vacuum below 2000 A rest)
redshifted by (1 + z), so the wavelengths handed to bagpipes are the vacuum ones moved to
that frame, ``lines.vac_to_model(wave_vac, z)`` (``model_frame: air_rest`` in
fit_settings.json). Every wavelength read back from bagpipes is moved back with
``from_model``. A fit_settings.json without ``model_frame`` predates this: its spectrum
was handed over in vacuum, and nothing is converted. The first and last fitted pixels, in
the model frame, are the domain of bagpipes' calibration polynomial (``spec_domain``, see
markhor.sed.calib).

Kept importable under Python 3.7 (the bagpipes environment); bagpipes itself is imported
lazily.
"""

import contextlib
import copy
import csv
import functools
import hashlib
import json
import os
import sys
import types
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np

from markhor import filters, lines
from markhor.manifest import fingerprint

PHOT_COLUMNS = ["mag_final", "mag_final_err"]
FLUX_PHOT_COLUMNS = ["fnu_final_ujy", "fnu_final_ujy_err"]
# bagpipes.photometry -> the phot_bagpipes.csv columns it fits
PHOTOMETRY_COLUMNS = OrderedDict([("mag", PHOT_COLUMNS), ("flux", FLUX_PHOT_COLUMNS)])
# With bagpipes.lines_in_sed the lines are in the model, so the photometry is not
# line-corrected (phot_correct: peg only).
NOLINE_PHOT_COLUMNS = ["fnu_noline_ujy", "fnu_noline_ujy_err"]
UJY_CGS = 1e-29               # erg/s/cm2/Hz per uJy
MODEL_FRAME = "air_rest"      # bagpipes' grids: air above 2000 A rest, x (1 + z)
LOW_SNR_WARN = 2.0            # flux mode: bands below this S/N are reported


# ---------------------------------------------------------------------------
# fit_settings.json
# ---------------------------------------------------------------------------

def _vacuum(wave, medium):
    """Observed wavelengths given in ``medium`` as a list of vacuum floats."""
    w = np.atleast_1d(np.asarray(wave, dtype=float))
    if medium == "air":
        w = np.atleast_1d(lines.air_to_vac(w))
    return [float(x) for x in w]


def to_model(wave_vac, settings):
    """Observed vacuum wavelengths -> the frame the fit handed to bagpipes."""
    frame = settings.get("model_frame")
    if frame is None:
        return np.asarray(wave_vac, dtype=float)
    if frame != MODEL_FRAME:
        raise ValueError("unknown model_frame {!r}".format(frame))
    return np.asarray(lines.vac_to_model(wave_vac, float(settings["z"])), dtype=float)


def from_model(wave_model, settings):
    """Wavelengths in the frame handed to bagpipes (its spectrum, its redshifted model grid)
    -> observed vacuum wavelengths."""
    frame = settings.get("model_frame")
    if frame is None:
        return np.asarray(wave_model, dtype=float)
    if frame != MODEL_FRAME:
        raise ValueError("unknown model_frame {!r}".format(frame))
    return np.asarray(lines.model_to_vac(wave_model, float(settings["z"])), dtype=float)


def spectrum_medium(path, default):
    """(medium, from_header): the AIRORVAC keyword of the spectrum, else ``default``."""
    from astropy.io import fits
    with fits.open(str(path)) as hdul:
        value = None
        for hdu in hdul:
            if "AIRORVAC" in hdu.header:
                value = str(hdu.header["AIRORVAC"]).strip().lower()
                break
    if value is None:
        return default, False
    if value.startswith("vac"):
        return "vacuum", True
    if value == "air":
        return "air", True
    raise ValueError("{}: AIRORVAC = '{}' is neither air nor vac".format(path, value))


def photometry_mode(value):
    """'mag' or 'flux' (None, i.e. a fit_settings.json that predates the key, is 'mag')."""
    mode = "mag" if value is None else str(value).strip().lower()
    if mode not in PHOTOMETRY_COLUMNS:
        raise ValueError("bagpipes.photometry must be one of {}, not {!r}".format(
            list(PHOTOMETRY_COLUMNS), value))
    return mode


def lines_in_sed(cfg):
    """True when bagpipes.lines_in_sed.enabled (markhor.sed.elines)."""
    block = cfg.bagpipes.get("lines_in_sed")
    return bool(block and block.get("enabled"))


def read_linefit_summary(path):
    with open(str(path)) as fh:
        return json.load(fh)


def flagged_bands(photometry_csv):
    """{band: reason} of the photometry table's flagged bands (qso_flag of
    photometry.qso_subtraction, fwd_flag of the forward model); empty when the table or the
    columns do not exist."""
    import csv
    from pathlib import Path
    if photometry_csv is None or not Path(str(photometry_csv)).is_file():
        return {}
    with open(str(photometry_csv)) as fh:
        rows = list(csv.DictReader(fh))
    out = OrderedDict()
    for r in rows:
        why = [(r.get(c) or "").strip() for c in ("qso_flag", "fwd_flag")]
        why = [w for w in why if w not in ("", "nan")]
        if why:
            out[r["band"].strip()] = "; ".join(why)
    return out


def line_dropped_bands(photometry_csv):
    """{band: reason} of the bands phot_correct dropped for predicted emission lines (the
    line_drop column of phot_bagpipes.csv; phot_correct.lines_outside_muse: predict): left out
    of the fit whatever bagpipes.drop_flagged_bands says."""
    from pathlib import Path
    if photometry_csv is None or not Path(str(photometry_csv)).is_file():
        return {}
    with open(str(photometry_csv)) as fh:
        rows = list(csv.DictReader(fh))
    out = OrderedDict()
    for r in rows:
        why = (r.get("line_drop") or "").strip()
        if why not in ("", "nan"):
            out[r["band"].strip()] = "lines: " + why
    return out


def band_err_floors(cfg, bands, floor):
    """{band: err_floor} of the bands whose own err_floor differs from bagpipes.phot_err_floor
    ``floor``; empty when none sets one (fit_settings.json then has no phot_err_floor_bands)."""
    out = OrderedDict()
    for b in bands:
        v = cfg.band(b).get("err_floor")
        if v is not None and float(v) != floor:
            out[b] = float(v)
    return out


def settings_from_config(cfg, photometry_csv, spectrum_fits=None, linefit_summary=None):
    """Everything that defines the fitted data (the fit_settings.json inputs block).

    With bagpipes.lines_in_sed, ``linefit_summary`` (linefit_summary.json) chooses the lines
    the model carries: those on the fitted spectrum are unmasked, and the photometry is
    the peg-only fnu_noline_ujy.
    """
    bp = cfg.bagpipes
    cube_medium = cfg.muse.wave_medium
    bands = cfg.sed_band_keys
    dropped = flagged_bands(photometry_csv) if bp.get("drop_flagged_bands") else {}
    # a band with drop_on_flag: false (e.g. WFC3, whose fwd_flag is a chi2 one) stays in
    dropped = OrderedDict((b, why) for b, why in dropped.items()
                          if b not in cfg.band_keys or cfg.band(b).get("drop_on_flag", True) is not False)
    for b, why in line_dropped_bands(photometry_csv).items():
        dropped[b] = "; ".join([dropped[b], why]) if b in dropped else why
    bands = [b for b in bands if b not in dropped]
    mode = photometry_mode(bp.get("photometry"))
    s = OrderedDict()
    s["name"] = cfg.name
    s["z"] = cfg.z
    s["bands"] = list(bands)
    if dropped:
        s["dropped_bands"] = dropped
    s["band_labels"] = [cfg.band(k).label for k in bands]
    s["filter_curves"] = [cfg.band(k).filter_curve for k in bands]
    s["photometry_csv"] = str(photometry_csv)
    s["photometry_mode"] = mode
    s["photometry_columns"] = list(PHOTOMETRY_COLUMNS[mode])
    s["phot_err_floor"] = float(bp.get("phot_err_floor") or 0.0)
    floors = band_err_floors(cfg, bands, s["phot_err_floor"])
    if floors:
        s["phot_err_floor_bands"] = floors
    s["spectrum_fits"] = None if spectrum_fits is None else str(spectrum_fits)
    s["spectrum_medium"] = None
    if spectrum_fits is not None:
        s["spectrum_medium"] = spectrum_medium(spectrum_fits, cube_medium)[0]
    s["wave_range"] = None if bp.wave_range is None else [float(w) for w in bp.wave_range]
    s["err_scale"] = float(bp.err_scale)
    s["mask_half_width"] = float(bp.mask_half_width)
    s["mask_lines"] = list(lines.LINES)
    s["sky_half_width"] = float(bp.sky_half_width)
    s["sky_lines_vac"] = _vacuum(cfg.lines.sky_lines or [], "air")     # sky lines are air
    s["notch_vac"] = _vacuum(cfg.muse.notch, cube_medium) if cfg.muse.notch else None
    s["n_live"] = int(bp.n_live)
    s["seed"] = int(bp.seed)
    s["sampler"] = "multinest"
    s["calib_order"] = int(bp.calib.order) if spectrum_fits is not None else None
    s["model_frame"] = MODEL_FRAME
    if lines_in_sed(cfg):
        from markhor.sed import elines
        if spectrum_fits is None:
            raise ValueError("bagpipes.lines_in_sed needs a fitted spectrum (bagpipes.use_spectrum)")
        if mode != "flux":
            raise ValueError("bagpipes.lines_in_sed needs bagpipes.photometry: flux")
        if linefit_summary is None:
            raise ValueError("bagpipes.lines_in_sed needs linefit_summary.json")
        summary = read_linefit_summary(linefit_summary)
        spec_lines, phot_lines = elines.plan(summary, s["wave_range"], float(cfg.lines.edge_margin))
        s["photometry_columns"] = list(NOLINE_PHOT_COLUMNS)
        s["mask_lines"] = [n for n in lines.LINES if n not in spec_lines]
        s["lines_in_sed"] = OrderedDict([("linefit_summary", str(linefit_summary)),
                                         ("spec_lines", spec_lines), ("phot_lines", phot_lines)])
    return s


def tuplify(obj):
    """Deep copy of ``obj`` with every two-number list made a tuple (a bagpipes fitted range).

    Longer lists (e.g. a continuity SFH's bin_edges) stay lists.
    """
    if isinstance(obj, dict):
        return {k: tuplify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        items = [tuplify(v) for v in obj]
        if len(items) == 2 and all(_is_number(v) for v in items):
            return tuple(items)
        return items
    return copy.deepcopy(obj)


def _is_number(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def calib_instructions(calib_cfg):
    """bagpipes' polynomial_bayesian calibration block (``*_testBagpipes.py:357-368``)."""
    c = {"type": "polynomial_bayesian"}
    for n in range(int(calib_cfg["order"]) + 1):
        pre = "c0" if n == 0 else "cn"
        key = str(n)
        c[key] = tuple(float(x) for x in calib_cfg[pre])
        c[key + "_prior"] = "Gaussian"
        c[key + "_prior_mu"] = float(calib_cfg[pre + "_mu"])
        c[key + "_prior_sigma"] = float(calib_cfg[pre + "_sigma"])
    return c


def fit_instructions_from_config(cfg, use_spectrum=None, settings=None):
    """cfg.bagpipes.fit_instructions with ranges as tuples, plus redshift and calib, and the
    ``lines`` component when ``settings`` has a lines_in_sed block (markhor.sed.elines).

    Plain dicts only: bagpipes stores str(fit_instructions) in the .h5 and eval()s it back.
    """
    bp = cfg.bagpipes
    use_spectrum = bp.use_spectrum if use_spectrum is None else use_spectrum
    fi = tuplify(bp.fit_instructions.to_dict())
    fi["redshift"] = cfg.z
    if use_spectrum:
        fi["calib"] = calib_instructions(bp.calib.to_dict())
    else:
        # without a spectrum the noise component (it scales the spectrum's errors) would only add
        # prior-only parameters to the sampler
        fi.pop("calib", None)
        fi.pop("noise", None)
    block = (settings or {}).get("lines_in_sed")
    if block:
        from markhor.sed import elines
        lcfg = bp.lines_in_sed
        fi[elines.COMPONENT] = elines.instructions(
            read_linefit_summary(block["linefit_summary"]), block["spec_lines"], block["phot_lines"],
            cfg.lines.sigma_v_bounds, cfg.lines.dz_bound, nsigma=lcfg.flux_prior_nsigma,
            factor_hi=lcfg.flux_prior_factor, phot_only_frac=lcfg.phot_only_frac)
    return fi


def write_settings(path, settings):
    from markhor.manifest import _json_default
    with open(str(path), "w") as fh:
        json.dump(settings, fh, indent=2, default=_json_default)


def read_settings(path):
    with open(str(path)) as fh:
        s = json.load(fh, object_pairs_hook=OrderedDict)
    s["fit_instructions"] = tuplify(s["fit_instructions"])      # plain dicts (see above)
    return s


def same_instructions(a, b):
    return _canon(a) == _canon(b)


def _canon(obj):
    if isinstance(obj, dict):
        return {k: _canon(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return tuple(_canon(v) for v in obj)
    if _is_number(obj):
        return float(obj)
    return obj


# ---------------------------------------------------------------------------
# photometry
# ---------------------------------------------------------------------------

def _cell(value):
    """A CSV cell as a float; an empty cell (how pandas writes nan) is nan."""
    value = value.strip()
    return float(value) if value else np.nan


def read_photometry_csv(path, bands, columns=PHOT_COLUMNS):
    """(value, error) arrays of ``columns`` for ``bands`` (in that order) from a table with a
    `band` column (mag_final by default)."""
    mag_col, err_col = columns
    with open(str(path)) as fh:
        rows = list(csv.DictReader(fh))
    by_band = {}
    for r in rows:
        by_band.setdefault(r["band"].strip(), []).append(r)
    mag, err = [], []
    for b in bands:
        found = by_band.get(b, [])
        if len(found) != 1:
            raise ValueError("{}: expected one row for band '{}', found {}".format(path, b, len(found)))
        for col in (mag_col, err_col):
            if col not in found[0]:
                raise ValueError("{}: no column '{}'".format(path, col))
        mag.append(_cell(found[0][mag_col]))
        err.append(_cell(found[0][err_col]))
    return np.array(mag), np.array(err)


def validate_photometry(photometry, filt_list, allow_nonpositive=False, names=None):
    """The pre-markhor sanity checks (``*_testBagpipes.py:59-73``).

    Finite values and positive errors always; a positive flux unless ``allow_nonpositive``
    (flux mode), where bands below S/N LOW_SNR_WARN are reported with a warning instead.
    ``names`` label the rows in the messages (default: the filter curves).
    """
    if photometry.shape[0] != len(filt_list):
        raise ValueError("Photometry rows ({}) != filters ({}).".format(photometry.shape[0], len(filt_list)))
    names = [str(n) for n in (filt_list if names is None else names)]
    if not np.all(np.isfinite(photometry)):
        bad = ~np.all(np.isfinite(photometry), axis=1)
        raise ValueError("Non-finite photometry values at indices: {} ({}).".format(
            np.where(~np.isfinite(photometry)), ", ".join(n for n, b in zip(names, bad) if b)))
    flux, err = photometry[:, 0], photometry[:, 1]
    if not allow_nonpositive and np.any(flux <= 0):
        raise ValueError("Non-positive flux values: {}.".format(flux[flux <= 0]))
    if np.any(err <= 0):
        raise ValueError("Non-positive flux errors: {} ({}).".format(
            err[err <= 0], ", ".join(n for n, e in zip(names, err) if e <= 0)))
    if allow_nonpositive:
        snr = flux / err
        low = snr < LOW_SNR_WARN
        if low.any():
            warnings.warn("photometry below S/N {:g}, fitted as flux +- error: {}".format(
                LOW_SNR_WARN, ", ".join("{} (S/N {:.2f})".format(n, s)
                                        for n, s, l in zip(names, snr, low) if l)))


def ujy_to_flambda(fnu_ujy, fnu_err_ujy, pivot):
    """Signed f_nu [uJy] (+ error) -> f_lambda (+ error) [erg/s/cm2/A] at the pivot wavelength.

    f_lambda = f_nu c / pivot^2, the conversion of filters.ab_mag_to_flambda without the
    magnitude, so the sign survives.
    """
    pivot = np.asarray(pivot, dtype=float)
    f_nu = np.asarray(fnu_ujy, dtype=float) * UJY_CGS
    f_nu_err = np.asarray(fnu_err_ujy, dtype=float) * UJY_CGS
    f_lam = f_nu * filters.C_ANG_PER_S / pivot ** 2
    f_lam_err = f_nu_err * filters.C_ANG_PER_S / pivot ** 2
    return f_lam, f_lam_err


def load_photometry(settings):
    """(n_band, 2) f_lambda and its error [erg/s/cm2/A] at each band's pivot."""
    mode = photometry_mode(settings.get("photometry_mode"))
    value, err = read_photometry_csv(settings["photometry_csv"], settings["bands"],
                                     settings["photometry_columns"])
    pivots = np.array([filters.load_filter(p).pivot for p in settings["filter_curves"]])
    if mode == "flux":
        flam, flam_err = ujy_to_flambda(value, err, pivots)
    else:
        flam, flam_err = filters.ab_mag_to_flambda(value, err, pivots)
    # Systematic floor (calibration, aperture and instrument-to-instrument terms the
    # formal errors leave out), a fraction of |flux| added in quadrature. Settings written
    # before the key existed have no floor; phot_err_floor_bands (a band's err_floor) replaces
    # it for those bands.
    floor = float(settings.get("phot_err_floor") or 0.0)
    per_band = settings.get("phot_err_floor_bands") or {}
    if per_band:
        floor = np.array([float(per_band.get(b, floor)) for b in settings["bands"]])
    if np.any(floor > 0):
        flam_err = np.sqrt(flam_err ** 2 + (floor * np.abs(flam)) ** 2)
    phot = np.column_stack([flam, flam_err])
    validate_photometry(phot, settings["filter_curves"], allow_nonpositive=(mode == "flux"),
                        names=settings["bands"])
    return phot


# ---------------------------------------------------------------------------
# spectrum
# ---------------------------------------------------------------------------

def read_spectrum(path):
    """(WAVE, FLUX, ERR) of the SPECTRUM table (else the first extension)."""
    import astropy.units as u
    from astropy.io import fits
    with fits.open(str(path)) as hdul:
        try:
            hdu = hdul["SPECTRUM"]
        except KeyError:
            hdu = hdul[1]
        unit = hdu.header.get("FLUXUNIT")
        if unit is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", u.UnitsWarning)      # "multiple slashes"
                scale = u.Unit(unit).to(u.erg / u.s / u.cm ** 2 / u.AA)
            if not np.isclose(scale, 1.0, rtol=1e-12, atol=0):
                raise ValueError("{}: FLUXUNIT '{}' is not erg/s/cm2/A".format(path, unit))
        tbl = hdu.data
        return (np.array(tbl["WAVE"], dtype=float), np.array(tbl["FLUX"], dtype=float),
                np.array(tbl["ERR"], dtype=float))


def spectrum_masks(wave_vac, flux, err, settings):
    """{reason: pixels dropped for that reason}, on the vacuum grid."""
    none = np.zeros(wave_vac.shape, dtype=bool)
    out = OrderedDict()
    wr = settings.get("wave_range")
    out["wave_range"] = ~((wave_vac >= wr[0]) & (wave_vac <= wr[1])) if wr else none
    names = settings.get("mask_lines") or []
    hw = float(settings.get("mask_half_width") or 0.0)
    out["emission_lines"] = (lines.emission_mask(wave_vac, float(settings["z"]), medium="vacuum",
                                                 half_width=hw, names=list(names))
                             if names and hw > 0 else none)
    out["sky_lines"] = lines.sky_mask(wave_vac, settings.get("sky_lines_vac") or [],
                                      float(settings.get("sky_half_width") or 0.0))
    out["notch"] = lines.notch_mask(wave_vac, settings.get("notch_vac"))
    out["bad_pixels"] = ~lines.valid_pixels(flux, err)
    return out


def _prepared_spectrum(settings):
    """(vacuum wavelengths, flux, scaled error, {mask: pixels}, drop) on the full grid."""
    wave, flux, err = read_spectrum(settings["spectrum_fits"])
    medium = settings["spectrum_medium"]
    if medium not in ("air", "vacuum"):
        raise ValueError("spectrum_medium must be 'air' or 'vacuum', not {!r}".format(medium))
    wave_vac = np.asarray(lines.air_to_vac(wave), dtype=float) if medium == "air" else wave
    err = err * float(settings["err_scale"])
    masks = spectrum_masks(wave_vac, flux, err, settings)
    drop = np.zeros(wave.shape, dtype=bool)
    for m in masks.values():
        drop |= m
    return wave_vac, flux, err, masks, drop


def spectrum_pixel_edges(settings):
    """(model-frame wavelengths, lo edges, hi edges) of the fitted pixels: the edges of the
    full grid (midpoints), so a pixel next to a masked stretch keeps its true width."""
    from markhor.sed.elines import midpoint_edges
    wave_vac, _, _, _, drop = _prepared_spectrum(settings)
    lo, hi = midpoint_edges(wave_vac)
    keep = ~drop
    return (to_model(wave_vac[keep], settings), to_model(lo[keep], settings),
            to_model(hi[keep], settings))


def load_spectrum(settings):
    """(spectrum (n, 3) [model-frame A, f_lambda, error], {mask: n pixels it drops}).

    The masks are applied on the vacuum grid; the kept wavelengths are then moved to the
    frame bagpipes' models are in (``to_model``).
    """
    wave_vac, flux, err, masks, drop = _prepared_spectrum(settings)
    spec = np.column_stack([to_model(wave_vac, settings), flux, err])[~drop]
    if spec.shape[0] < 2:
        raise ValueError("{}: only {} spectrum pixels survive the masks".format(
            settings["spectrum_fits"], spec.shape[0]))
    if np.any(np.diff(spec[:, 0]) <= 0):
        raise ValueError("{}: wavelengths are not strictly increasing".format(settings["spectrum_fits"]))
    counts = OrderedDict((k, int(v.sum())) for k, v in masks.items())
    counts["kept"] = int(spec.shape[0])
    return spec, counts


def load_fit_data(settings):
    """(spectrum or None, photometry, mask counts) exactly as handed to bagpipes."""
    phot = load_photometry(settings)
    if not settings.get("spectrum_fits"):
        return None, phot, {}
    spec, counts = load_spectrum(settings)
    return spec, phot, counts


def data_sha1(spectrum, photometry):
    h = hashlib.sha1()
    for a in (spectrum, photometry):
        if a is None:
            h.update(b"none")
            continue
        a = np.ascontiguousarray(a, dtype=np.float64)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def describe_data(settings, spectrum, photometry):
    """Add the data-derived fields (pixel count, calib domain, digest, input fingerprints)."""
    s = OrderedDict(settings)
    s["n_spec_pixels"] = None if spectrum is None else int(spectrum.shape[0])
    s["spec_domain"] = None if spectrum is None else [float(spectrum[0, 0]), float(spectrum[-1, 0])]
    s["pivots"] = [float(filters.load_filter(p).pivot) for p in settings["filter_curves"]]
    s["data_sha1"] = data_sha1(spectrum, photometry)
    s["inputs"] = input_fingerprints(settings)
    return s


def input_fingerprints(settings):
    out = OrderedDict()
    out["photometry_csv"] = fingerprint(settings["photometry_csv"])
    if settings.get("spectrum_fits"):
        out["spectrum_fits"] = fingerprint(settings["spectrum_fits"])
    out["filter_curves"] = [fingerprint(p) for p in settings["filter_curves"]]
    if settings.get("lines_in_sed"):
        out["linefit_summary"] = fingerprint(settings["lines_in_sed"]["linefit_summary"])
    return out


def changed_inputs(settings):
    """Recorded input files whose content (sha1) differs from what the fit read."""
    rec = settings.get("inputs") or {}
    now = input_fingerprints(settings)
    changed = []
    for key in ("photometry_csv", "spectrum_fits", "linefit_summary"):
        if key in rec and rec[key].get("sha1") != now.get(key, {}).get("sha1"):
            changed.append(rec[key]["path"])
    for a, b in zip(rec.get("filter_curves", []), now["filter_curves"]):
        if a.get("sha1") != b.get("sha1"):
            changed.append(a["path"])
    return changed


def check_data(settings, spectrum, photometry):
    """Raise unless the rebuilt arrays are bit-identical to the fitted ones."""
    want = settings.get("data_sha1")
    if want is None:
        return
    got = data_sha1(spectrum, photometry)
    if got != want:
        raise RuntimeError(
            "the rebuilt bagpipes data differ from what sed_fit fitted (data_sha1 {} != {}); "
            "changed inputs: {}. Rerun sed_fit.".format(got, want, changed_inputs(settings) or "none"))


# ---------------------------------------------------------------------------
# bagpipes plumbing
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def bagpipes_workdir(path, create=True):
    """Run bagpipes inside ``path``.

    bagpipes reads and writes ./pipes/... relative to the cwd, but creates those directories
    under the cwd it was *imported* from (bagpipes.utils.working_dir), so both are pointed at
    ``path`` and restored afterwards.
    """
    import bagpipes  # noqa: F401
    butils = sys.modules["bagpipes.utils"]
    path = Path(path).resolve()
    if create:
        for sub in ("posterior", "plots", "cats"):
            (path / "pipes" / sub).mkdir(parents=True, exist_ok=True)
    elif not (path / "pipes" / "posterior").is_dir():
        raise IOError("no bagpipes tree at {}".format(path / "pipes"))
    old_cwd, old_wd = os.getcwd(), butils.working_dir
    os.chdir(str(path))
    butils.working_dir = str(path)
    # bagpipes squeezes the photometry of a one-band fit to a scalar, which its posterior quantities
    # cannot size (posterior.get_advanced_quantities): keep it 1-d (a no-op for several bands)
    fs_cls = sys.modules["bagpipes.filters.filter_set"].filter_set
    old_phot = fs_cls.get_photometry

    def get_photometry(self, *args, **kwargs):
        return np.atleast_1d(old_phot(self, *args, **kwargs))
    fs_cls.get_photometry = get_photometry
    try:
        yield path
    finally:
        os.chdir(old_cwd)
        butils.working_dir = old_wd
        fs_cls.get_photometry = old_phot


@contextlib.contextmanager
def seeded_multinest(seed):
    """Pass ``seed`` to the pymultinest.run call inside bagpipes' fit.fit().

    fit.fit() takes no seed and pymultinest.run defaults to seed=-1 (the system clock).
    Without a working MultiNest the fit uses bagpipes' nautilus sampler; the seed then goes to
    nautilus's Sampler instead (see fit_sampler).
    """
    import bagpipes  # noqa: F401
    module = sys.modules["bagpipes.fitting.fit"]
    if fit_sampler() == "multinest":
        name, old = "pmn", module.pmn
        new = types.SimpleNamespace(run=functools.partial(old.run, seed=int(seed)))
    else:
        name, old = "Sampler", module.Sampler
        new = functools.partial(old, seed=int(seed))
    setattr(module, name, new)
    try:
        yield
    finally:
        setattr(module, name, old)


def multinest_usable():
    """True when bagpipes imported pymultinest AND the MultiNest library behind it has its entry
    point. pymultinest can import without the library (pip installs it as a bagpipes dependency;
    on macOS it then binds to the running program), and the fit would fail at its first call."""
    import bagpipes  # noqa: F401
    module = sys.modules["bagpipes.fitting.fit"]
    if not getattr(module, "multinest_available", hasattr(module, "pmn")):
        return False
    try:
        return hasattr(sys.modules["pymultinest.run"].lib, "run")
    except Exception:
        return False


def fit_sampler():
    """The sampler to hand to bagpipes' fit.fit(): "multinest" when pymultinest and its library
    load (multinest_usable), else "nautilus"."""
    import bagpipes  # noqa: F401
    module = sys.modules["bagpipes.fitting.fit"]
    if multinest_usable():
        return "multinest"
    if not getattr(module, "nautilus_available", False):
        raise RuntimeError("bagpipes found neither a working MultiNest (pymultinest and its library) "
                           "nor nautilus: install one")
    return "nautilus"


def line_patch(settings):
    """markhor.sed.elines.LinePatch for this fit when it models lines, else a no-op."""
    from markhor.sed import elines
    spectra = [spectrum_pixel_edges(settings)] if settings.get("lines_in_sed") else []
    return elines.maybe_patch(settings["fit_instructions"], spectra)


def make_galaxy(settings, spectrum, photometry):
    """The bagpipes galaxy (ID = target name) for the prepared arrays."""
    import bagpipes
    has_spec = spectrum is not None

    def load_data(_id=None):
        if has_spec:
            return np.array(spectrum, dtype=float), np.array(photometry, dtype=float)
        return np.array(photometry, dtype=float)

    galaxy = bagpipes.galaxy(ID=settings["name"], load_data=load_data,
                             filt_list=list(settings["filter_curves"]), spectrum_exists=has_spec,
                             phot_units="ergscma", spec_units="ergscma")
    if has_spec and not np.array_equal(galaxy.spectrum, spectrum):
        raise RuntimeError("bagpipes altered the spectrum (edge trimming or a masks/ file)")
    return galaxy
