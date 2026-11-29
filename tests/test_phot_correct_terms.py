"""phot_correct's per-band calibration terms (flux_scale_mag, zp_sys_mag, aperture_ee_arcsec,
crnl), the predicted lines (phot_correct.lines_outside_muse) and sed.fit's per-band err_floor,
drop_on_flag and line_drop."""

import ctypes
import os
import sys

# The env's libstdc++ must be loaded before pandas pulls in the older /lib64 one (test_peg_check.py).
if os.path.exists(os.path.join(sys.prefix, "lib", "libstdc++.so.6")):
    ctypes.CDLL(os.path.join(sys.prefix, "lib", "libstdc++.so.6"), mode=ctypes.RTLD_GLOBAL)

import csv
import json
import textwrap

import numpy as np
import pandas as pd
import pytest

from markhor import phot_correct as pc
from markhor.config import load_config, load_settings
from markhor.context import Context
from markhor.layout import Layout

LN = 0.4 * np.log(10)

TARGET = """
target: {name: T, field: F, ra: 10.0, dec: -20.0, z: %(z)s}
paths: {data_dir: /nonexistent}
muse: {cube: cube.fits}
segmap: {file: seg.fits}
bands:
  - {key: g, image: g.fits, filter_curve: markhor:filters/decam_g.txt, flux_method: as_is,
     mag_method: zeropoint, zp: 22.5%(g)s}
  - {key: i, image: i.fits, filter_curve: markhor:filters/decam_i.txt, flux_method: as_is,
     mag_method: zeropoint, zp: 22.5%(i)s}
  - {key: z, image: z.fits, filter_curve: markhor:filters/decam_z.txt, flux_method: as_is,
     mag_method: zeropoint, zp: 22.5%(zb)s}
  - {key: F814W_HST, image: f.fits, filter_curve: markhor:filters/acs_wfc_f814w.txt,
     flux_method: as_is, mag_method: photflam, space: true}
  - {key: wfc3_f160w, image: w.fits, filter_curve: markhor:filters/wfc3ir_f160w.txt, flux_method: as_is,
     mag_method: zeropoint, zp: 25.9358%(w)s}
photometry:
  peg: {reference: null}
%(extra)s
"""


def _ctx(tmp_path, z=0.40, fnu=None, err_frac=0.05, notes=None, extra="", ews=None, **band_keys):
    """phot_correct context on a synthetic run: dereddened f_nu ``fnu`` {band: uJy} (default 1),
    errors err_frac of it; ``band_keys`` {g|i|zb|w: ', key: value, ...'} appended to a band."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "settings.yaml").write_text(textwrap.dedent("""
        envs: {fitting: python}
        output_root: %s
        read_only_roots: [/nonexistent/raw]
    """ % (tmp_path / "runs")))
    keys = {k: band_keys.get(k, "") for k in ("g", "i", "zb", "w")}
    (tmp_path / "t.yaml").write_text(TARGET % dict(z=z, extra=extra, **keys))
    cfg = load_config(tmp_path / "t.yaml")
    settings = load_settings(tmp_path / "settings.yaml")
    layout = Layout(cfg, settings)
    fnu = dict({b: 1.0 for b in cfg.band_keys}, **(fnu or {}))
    rows = []
    for b in cfg.band_keys:
        f = fnu[b]
        e = err_frac * abs(f) if f != 0 else 0.1
        m = -2.5 * np.log10(f) + 23.9 if f > 0 else np.nan
        rows.append({"band": b, "mag_ab": m + 0.05, "mag_ab_err": e / f / LN if f > 0 else np.nan,
                     "mag_ab_dered": m, "mag_ab_dered_err": e / f / LN if f > 0 else np.nan,
                     "fnu_ujy": f * 10 ** (-0.02), "fnu_ujy_err": e * 10 ** (-0.02),
                     "fnu_dered_ujy": f, "fnu_dered_ujy_err": e, "method": "fwdmodel",
                     "fwd_note": (notes or {}).get(b, ""), "qso_flag": "", "fwd_flag": ""})
    pd.DataFrame(rows).to_csv(str(layout.product("photometry", "table")), index=False)
    if ews is None:
        ews = [_line("Hbeta", 4862.721, z, 1e-17, 20.0, 15.0), _line("OIII_5008", 5008.239, z, 3e-17, 60.0, 30.0)]
    pd.DataFrame(ews).to_csv(str(layout.product("linefit", "ews")), index=False)
    with open(str(layout.product("linefit", "summary")), "w") as fh:
        json.dump({"medium": "air", "lines": [r["line"] for r in ews], "dropped": {}}, fh)
    return Context(cfg, settings, layout, "phot_correct")


def _line(name, rest, z, flux, ew, snr, ew_rel=None):
    """An ews.csv row; ``ew_rel`` the EW's relative error (default: the flux's, a well-measured
    continuum)."""
    from markhor.lines import vac_to_air
    f_rel = 1.0 / snr
    ew_rel = f_rel * 1.05 if ew_rel is None else ew_rel
    return {"line": name, "wave_rest_vac": rest, "wave_obs": float(vac_to_air(rest * (1 + z))), "flux": flux,
            "flux_err_lo": flux * f_rel, "flux_err_hi": flux * f_rel, "ew_obs": ew, "ew_obs_err_lo": ew * ew_rel,
            "ew_obs_err_hi": ew * ew_rel, "snr": snr, "tied_to": ""}


def _psf_npz(path, sigma_arcsec, scale=0.05, with_curve=False):
    h = 200
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1] * scale
    psf = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma_arcsec ** 2))
    psf /= psf.sum()
    extra = {}
    if with_curve:
        r = np.array([0.5, 1.0, 2.0, 3.0, 10.0])
        extra = {"ee_radii": r, "ee": 1 - np.exp(-r ** 2 / (2 * sigma_arcsec ** 2))}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(path), psf=psf, scale_os=np.array(scale), pixel_scale=np.array(0.168), **extra)


# ---- calibration terms ---------------------------------------------------------------


def test_ee_from_npz_curve_or_psf(tmp_path):
    sig = 0.6
    _psf_npz(tmp_path / "a.npz", sig)
    _psf_npz(tmp_path / "b.npz", sig, with_curve=True)
    exact = 1 - np.exp(-2.016 ** 2 / (2 * sig ** 2))
    assert pc.ee_from_npz(tmp_path / "a.npz", 2.016) == pytest.approx(exact, abs=2e-3)
    # the stored curve, interpolated linearly (as T1's t1_lib.ee_from_npz)
    e2, e3 = (1 - np.exp(-r ** 2 / (2 * sig ** 2)) for r in (2.0, 3.0))
    assert pc.ee_from_npz(tmp_path / "b.npz", 2.016) == pytest.approx(e2 + 0.016 * (e3 - e2), rel=1e-12)


def test_unknown_band_key_is_still_an_error(tmp_path):
    from markhor.config import ConfigError
    with pytest.raises(ConfigError, match="unknown keys"):
        _ctx(tmp_path, g=", flux_scale: 0.1")


# ---- predicted lines -----------------------------------------------------------------

def _flat_continuum(fnu_ujy=1.0):
    return pc.photometric_continuum([4000.0, 12000.0], [fnu_ujy, fnu_ujy])


def test_predict_case_b_without_a_decrement():
    z = 0.40
    ews = pd.DataFrame([_line("Hbeta", 4862.721, z, 1e-17, 20.0, 15.0),
                        _line("OIII_5008", 5008.239, z, 3e-17, 60.0, 30.0)])
    cont = _flat_continuum()
    res = pc.predict(z, ews, cont)
    scale = np.median([20.0 * cont(ews.wave_obs[0]) / 1e-17, 60.0 * cont(ews.wave_obs[1]) / 3e-17])
    assert res["scale"] == pytest.approx(scale, rel=1e-12) and res["anchor"] == "Hbeta" and res["ebv"] == 0.0
    L = res["lines"]
    assert "Hbeta" not in L and "OIII_5008" not in L                    # corrected by their EWs
    hb = 1e-17 * scale
    assert L["Halpha"][1] == pytest.approx(pc.CASE_B["Halpha"] * hb, rel=1e-12)
    assert L["Hgamma"][1] == pytest.approx(pc.CASE_B["Hgamma"] * hb, rel=1e-12)
    assert L["NII_6585"][1] == pytest.approx(pc.RATIOS["NII6585_over_Halpha"] * pc.CASE_B["Halpha"] * hb, rel=1e-12)
    assert L["OIII_4960"][1] == pytest.approx(3e-17 * scale / 2.98, rel=1e-12)
    assert L["OII_3727"][1] + L["OII_3729"][1] == pytest.approx(pc.RATIOS["OII_over_Hbeta"] * hb, rel=1e-12)
    from markhor.lines import vac_to_air
    assert L["Halpha"][0] == pytest.approx(float(vac_to_air(6564.61 * 1.4)), rel=1e-12)
    assert "Halpha_deficit" not in L


def test_predict_dust_from_the_balmer_decrement():
    z = 0.10
    ews = pd.DataFrame([_line("Hbeta", 4862.721, z, 1e-17, 20.0, 15.0),
                        _line("Halpha", 6564.61, z, 4e-17, 80.0, 40.0)])
    res = pc.predict(z, ews, _flat_continuum())
    k = {n: float(pc.calzetti_k(w)) for n, w in pc.PRED_LINES}
    ebv = 2.5 / (k["Hbeta"] - k["Halpha"]) * np.log10(4.0 / pc.CASE_B["Halpha"])
    assert res["ebv"] == pytest.approx(ebv, rel=1e-12) and res["anchor"] == "Halpha"
    ha = 4e-17 * res["scale"]
    pab = ha * pc.CASE_B["Pabeta"] / pc.CASE_B["Halpha"] * 10 ** (-0.4 * ebv * (k["Pabeta"] - k["Halpha"]))
    assert res["lines"]["Pabeta"][1] == pytest.approx(pab, rel=1e-12)
    assert pab > ha * pc.CASE_B["Pabeta"] / pc.CASE_B["Halpha"]          # dust: more Pa-beta per Halpha


def test_spectrum_scale_needs_a_measured_continuum():
    """A line on an undetected continuum (EW error >> flux error) does not set the scale: a
    flux-calibrated spectrum falls back to 1, a relative one predicts nothing."""
    z = 0.4
    ews = pd.DataFrame([_line("Hbeta", 4862.721, z, 1e-17, 700.0, 10.0, ew_rel=2.0),
                        _line("OIII_5008", 5008.239, z, 3e-17, 2000.0, 20.0, ew_rel=1.0)])
    cont = _flat_continuum()
    scale, n, how = pc.spectrum_scale(ews, cont, absolute=True)
    assert scale == 1.0 and n == 0
    assert pc.predict(z, ews, cont)["lines"]["Halpha"][1] == pytest.approx(pc.CASE_B["Halpha"] * 1e-17, rel=1e-12)
    res = pc.predict(z, ews, cont, absolute=False)
    assert res["lines"] == {} and res["anchor"] is None
    # lines beyond the continuum's bands are not used either
    narrow = pc.photometric_continuum([8000.0, 9000.0], [1.0, 1.0])
    good = pd.DataFrame([_line("Hbeta", 4862.721, z, 1e-17, 20.0, 15.0)])
    assert pc.spectrum_scale(good, narrow, absolute=False)[1] == 0


def test_predict_nothing_without_an_anchor_line():
    ews = pd.DataFrame([_line("NeIII_3869", 3869.86, 0.4, 1e-18, 5.0, 4.0)])
    res = pc.predict(0.4, ews, _flat_continuum())
    assert res["lines"] == {} and res["anchor"] is None


def test_line_ujy_is_line_flux_ratio():
    from markhor.filters import load_filter
    from markhor.config import MARKHOR_ROOT
    from markhor.photometry import line_flux_ratio
    filt = load_filter(str(MARKHOR_ROOT / "filters" / "decam_z.txt"))
    u = pc.line_ujy(filt, [9190.0], [3e-17])
    r = line_flux_ratio(filt, np.array([9190.0]), np.array([3e-17]), 2.0)     # frac / (1 - frac)
    assert u / 2.0 == pytest.approx(r / (1 + r), rel=1e-12)


def test_lines_mode_accepts_a_bare_off(tmp_path):
    from markhor.stages.phot_correct import lines_mode
    ctx = _ctx(tmp_path, extra="phot_correct: {lines_outside_muse: off}")      # YAML: false
    assert lines_mode(ctx.cfg) == "off"
    ctx = _ctx(tmp_path, extra="phot_correct: {lines_outside_muse: guess}")
    with pytest.raises(ValueError, match="off or predict"):
        lines_mode(ctx.cfg)


# ---- sed.fit: per-band err_floor, drop_on_flag, line_drop ------------------------------


def test_sed_fit_settings_unchanged_without_the_new_keys(tmp_path):
    from markhor.sed import fit as F
    ctx = _ctx(tmp_path, extra="bagpipes: {drop_flagged_bands: true, phot_err_floor: 0.05}")
    p = tmp_path / "pb.csv"
    with open(str(p), "w") as fh:
        fh.write("band,fnu_final_ujy,fnu_final_ujy_err,qso_flag,fwd_flag\n")
        for b in ctx.cfg.band_keys:
            fh.write("{},1,0.1,,{}\n".format(b, "chi2" if b == "g" else ""))
    s = F.settings_from_config(ctx.cfg, p)
    assert s["dropped_bands"] == {"g": "chi2"} and "phot_err_floor_bands" not in s


def test_per_target_note_ignores_the_fallback_note():
    # imgfwd writes "no per-target band PSF: the field's" when a band has per_target/ but no file for
    # this target; only the plain note means the per-target PSF was used
    assert pc.PER_TARGET_NOTE.search("per-target band PSF")
    assert pc.PER_TARGET_NOTE.search("scene; per-target band PSF")
    assert not pc.PER_TARGET_NOTE.search("no per-target band PSF: the field's")
