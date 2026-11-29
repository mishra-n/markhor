"""markhor.slitspec (slit spectra read in place) and markhor.sed.slitcal (their calibration against
the photometric bagpipes fit), on synthetic spectra."""

import io
import zipfile

import numpy as np
import pytest
from astropy.io import fits

from markhor import lines as L
from markhor import slitspec as S
from markhor.sed import slitcal

STEP = 1.89
WAVE = 3850.0 + STEP * np.arange(3783)
Z = 0.2


def _sky(wave, fwhm=9.0):
    """A continuum plus isolated night-sky lines of the given FWHM (the [OI] lines in vacuum)."""
    sig = fwhm / 2.3548
    sky = 1000.0 + 0.0 * wave
    for lam in (5578.887, 6302.046, 6365.536, 7343.0, 7915.0, 8346.0, 8919.6, 9441.0):
        sky = sky + 30000.0 * np.exp(-0.5 * ((wave - lam) / sig) ** 2)
    return sky


def _galaxy(wave, rng, noise=5.0):
    cont = 100.0 * (wave / 7000.0) ** -1
    flux = cont.copy()
    for name, amp in (("Hbeta", 300.0), ("OIII_5008", 900.0), ("Halpha", 1500.0)):
        lam = L.rest_wavelength(name) * (1 + Z)
        flux += amp / (2.0 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((wave - lam) / 2.0) ** 2) * STEP
    return flux + rng.normal(0, noise, wave.size), np.full(wave.size, noise)


def _spec1d_hdul(flux, err, mask=None):
    cols = [fits.Column(name=n, format="D", array=a) for n, a in (
        ("wave", WAVE), ("flux", flux), ("error", err), ("mask", mask if mask is not None else np.ones(WAVE.size)),
        ("model", flux * 0), ("flat", flux * 0), ("arc", flux * 0), ("raw", flux / 2.0), ("rawerr", err / 2.0))]
    return fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)])


def _1dspec_hdul(flux, err, sky):
    data = np.vstack([flux / 2.0, err / 2.0, sky, sky * 0 + 1e5, flux, err])
    h = fits.Header()
    h.update({"CRVAL1": 3850.0, "CD1_1": STEP, "CRPIX1": 1.0, "UT-DATE": "2019-11-02", "UT-TIME": "02:44:45",
              "SITELAT": -29.01423, "SITELONG": -70.69242, "SITEALT": 2405, "EXPTIME": 4800.0})
    return fits.HDUList([fits.PrimaryHDU(data, h)])


def test_formats_zip_and_aux(tmp_path):
    rng = np.random.RandomState(1)
    flux, err = _galaxy(WAVE, rng)
    sky = _sky(WAVE)
    a = tmp_path / "m_spec1D" / "m_3_J1.fits"
    a.parent.mkdir()
    _spec1d_hdul(flux, err).writeto(str(a))
    b = tmp_path / "m" / "J1_1dspec.fits"
    b.parent.mkdir()
    _1dspec_hdul(flux, err, sky).writeto(str(b))
    # a cosmos cube with the target in slit 2
    cube = np.zeros((6, 3, WAVE.size))
    cube[:, 1] = np.vstack([flux / 2, err / 2, sky, sky, flux, err])
    h = fits.Header({"CRVAL1": 3850.0, "CD1_1": STEP, "CRPIX1": 1.0, "OBJ001": "X", "OBJ002": "J1", "OBJ003": "Y"})
    c = tmp_path / "m_1spec.fits"
    fits.PrimaryHDU(cube, h).writeto(str(c))
    zpath = tmp_path / "arch.zip"
    buf = io.BytesIO()
    _spec1d_hdul(flux, err).writeto(buf)
    with zipfile.ZipFile(str(zpath), "w") as zf:
        zf.writestr("night/m_spec1D/m_3_J1.fits", buf.getvalue())
    for slit in ({"file": str(a), "format": "spec1d", "aux_file": str(b)},
                 {"file": str(b), "format": "1dspec"},
                 {"file": str(c), "format": "cosmos", "object": "J1"},
                 {"file": str(zpath), "member": "night/m_spec1D/m_3_J1.fits", "format": "spec1d"}):
        spec = S.read(slit)
        assert np.allclose(spec["flux"], flux) and np.allclose(spec["wave"], WAVE)
    assert S.read({"file": str(a), "format": "spec1d", "aux_file": str(b)})["sky"] is not None
    assert S.read({"file": str(c), "format": "cosmos", "object": "J1"})["sky"] is None   # not on the frame
    with pytest.raises(S.SlitError):
        S.read({"file": str(c), "format": "cosmos", "object": "nobody"})


def test_prepare_masks_lsf_noise_and_heliocentric(tmp_path):
    rng = np.random.RandomState(2)
    flux, err = _galaxy(WAVE, rng, noise=5.0)
    err_reported = err / 1.5                        # the pipeline underestimates the noise by 1.5x
    sky = _sky(WAVE, fwhm=9.0)
    hdr = dict(_1dspec_hdul(flux, err, sky)[0].header)
    spec = {"wave": WAVE.copy(), "flux": flux, "err": err_reported, "sky": sky, "raw": flux / 2,
            "rawerr": err_reported / 2, "model": None, "tool_good": None, "header": hdr}
    slit = {"instrument": "LDSS3", "medium": "vacuum", "flux": "relative", "heliocentric": "auto",
            "telluric": "mask", "lsf_floor": 0.6}
    res = S.prepare(spec, slit, Z, 28.7, -7.2)
    k = dict((a, b) for a, b, _ in res["keys"])
    assert k["SKYMED"] == "vacuum" and abs(k["SKYDVAC"]) < 0.2
    assert k["HELIOCOR"] and abs(k["HELIOVEL"]) < 35.0
    c0, c1 = res["lsf"]
    assert c0 == pytest.approx(9.0, rel=0.05) and k["LSFSRC"] == "sky"
    assert k["NOISEFAC"] == pytest.approx(1.5, rel=0.15)
    # the trusted range and the telluric bands carry no weight
    assert np.all(res["err"][res["wave"] < 5000.0] == 0) and np.all(res["err"][res["wave"] > 9800.0] == 0)
    a_band = (res["wave"] > 7600) & (res["wave"] < 7690)
    assert np.all(res["err"][a_band] == 0) and np.all(res["maskbits"][a_band] & S.BIT_TELLURIC)
    # the fitted LSF is the floor times the sky's
    assert float(L.lsf_sigma(7000.0, k["LSF"])) == pytest.approx(0.6 * 9.0 / 2.3548, rel=0.06)


def test_lsf_sigma_fwhm_poly():
    assert float(L.lsf_sigma(7000.0, "fwhm_poly:10.0,1.0")) == pytest.approx(10.0 / 2.3548)
    assert float(L.lsf_sigma(8000.0, "fwhm_poly:10.0,1.0")) == pytest.approx(11.0 / 2.3548)
    with pytest.raises(ValueError):
        L.lsf_sigma(7000.0, "gauss:3")


def test_ew_scale_keeps_ratios_and_recovers_the_photometric_scale():
    rng = np.random.RandomState(3)
    # three line windows; the slit's relative calibration is the model's shape x a constant 1e-20
    true_k = 1.2e-20
    model_cont = np.array([3e-18, 2.5e-18, 1.8e-18])                       # per window, physical units
    n_post, n_chain = 400, 3000
    cm = model_cont[None, :] * (1 + 0.03 * rng.standard_normal((n_post, 1)))      # 3% model spread
    slit_cont = model_cont / true_k
    cs = slit_cont[None, :] * (1 + 0.08 * rng.standard_normal((n_chain, 3)))      # baselines at S/N ~ 12
    windows = [(0, 0, ["Hbeta"]), (1, 1, ["OIII_5008"]), (2, 2, ["Halpha", "NII_6585"])]
    res = slitcal.ew_scale(cm, cs, windows, seed=1)
    assert res["scale"] == pytest.approx(true_k, rel=0.03)
    assert res["n_windows"] == 3 and all(w["used"] for w in res["windows"])
    # the scale's spread combines the baselines' noise (averaged over 3 windows) and the model's
    assert 0.03 < np.std(res["k"]) / res["scale"] < 0.09
    assert slitcal.check(res, min_snr=3.0) == []
    # a single k per sample: every line keeps the spectrum's ratio
    assert res["k"].ndim == 1 and res["k"].size == n_post


def test_ew_scale_ignores_undetected_baselines_and_fails_without_any():
    rng = np.random.RandomState(4)
    cm = np.full((100, 2), 2e-18)
    cs = np.column_stack([rng.normal(200.0, 10.0, 2000), rng.normal(5.0, 10.0, 2000)])   # 2nd: S/N 0.5
    res = slitcal.ew_scale(cm, cs, [(0, 0, ["Halpha"]), (1, 1, ["Hbeta"])])
    assert [w["used"] for w in res["windows"]] == [True, False]
    assert res["scale"] == pytest.approx(2e-18 / 200.0, rel=0.05)
    with pytest.raises(ValueError, match="no line window"):
        slitcal.ew_scale(cm, np.column_stack([rng.normal(0, 10, 2000)] * 2), [(0, 0, ["Halpha"]), (1, 1, ["Hbeta"])])


def test_line_scale_per_line_removes_the_slit_calibration_tilt():
    rng = np.random.RandomState(5)
    # Hbeta and Halpha windows; the slit's relative calibration is tilted: blue light is lost 40%
    # more than red (throughput t), so the slit's Halpha/Hbeta is 1.4x the true ratio
    model_cont = np.array([2e-18, 1.5e-18])            # physical continuum at Hbeta, Halpha
    true_flux = np.array([1e-16, 4e-16])                # true decrement 4.0
    t = np.array([1.0 / 1.4, 1.0]) * 1e20              # slit units per physical unit
    n_chain, n_post, n_draw = 4000, 300, 5000
    cs = (model_cont * t)[None, :] * (1 + 0.05 * rng.standard_normal((n_chain, 2)))   # baselines S/N 20
    raw = (true_flux * t)[None, :] * (1 + 0.03 * rng.standard_normal((n_chain, 2)))
    cm = model_cont[None, :] * (1 + 0.02 * rng.standard_normal((n_post, 1)))
    ci, pi = rng.randint(n_chain, size=n_draw), rng.randint(n_post, size=n_draw)
    k = np.median(cm / np.median(cs, axis=0), axis=0).mean()            # a single global scale
    cal_global = np.full((n_draw, 2), k)
    calib, modes, snrs, frac = slitcal.line_scale(cal_global, ci, pi, cs, cm, 3.0)
    assert modes == ["ew", "ew"] and np.all(snrs > 15) and np.all(frac == 0)
    flux = raw[ci] * calib
    assert np.median(flux, axis=0) == pytest.approx(true_flux, rel=0.02)
    assert np.median(flux[:, 1] / flux[:, 0]) == pytest.approx(4.0, rel=0.03)
    # the global scale keeps the slit's tilted decrement
    assert np.median(raw[ci][:, 1] / raw[ci][:, 0]) == pytest.approx(5.6, rel=0.03)


def test_line_scale_keeps_the_global_scale_on_undetected_baselines():
    rng = np.random.RandomState(6)
    n_chain, n_draw = 3000, 2000
    cs = np.column_stack([rng.normal(100.0, 5.0, n_chain), rng.normal(4.0, 2.0, n_chain)])   # S/N 20, 2
    cm = np.full((50, 2), 1e-18)
    ci, pi = rng.randint(n_chain, size=n_draw), rng.randint(50, size=n_draw)
    cal_global = np.full((n_draw, 2), 1e-20)
    calib, modes, snrs, frac = slitcal.line_scale(cal_global, ci, pi, cs, cm, 3.0)
    assert modes == ["ew", "global"] and frac[1] == 1.0
    assert np.all(calib[:, 1] == 1e-20)
    assert np.median(calib[:, 0]) == pytest.approx(1e-20, rel=0.02)


def test_line_scale_one_factor_per_window_keeps_ratios_inside_it():
    rng = np.random.RandomState(7)
    # one window: [NII]6549, Halpha, [NII]6585; the slit baseline is noisier at the edges
    n_chain, n_post, n_draw = 4000, 200, 4000
    cs = np.column_stack([rng.normal(100, 12, n_chain), rng.normal(100, 5, n_chain), rng.normal(100, 14, n_chain)])
    cm = np.full((n_post, 3), 1e-18)
    ci, pi = rng.randint(n_chain, size=n_draw), rng.randint(n_post, size=n_draw)
    calib, modes, snrs, frac = slitcal.line_scale(np.full((n_draw, 3), 1e-20), ci, pi, cs, cm, 3.0,
                                                  groups=[(1, [0, 1, 2])])
    assert modes == ["ew"] * 3
    assert np.all(calib[:, 0] == calib[:, 1]) and np.all(calib[:, 2] == calib[:, 1])
    assert np.allclose(snrs, 20.0, rtol=0.1)


def test_dropouts_masks_holes_not_lines_or_absorption():
    rng = np.random.RandomState(8)
    w = np.arange(5000.0, 6000.0, 2.0)
    f = 100.0 + rng.normal(0, 3.0, w.size)
    e = np.full(w.size, 3.0)
    f[(w > 5300) & (w < 5330)] = rng.normal(0, 3.0, ((w > 5300) & (w < 5330)).sum())   # a 30 A hole
    f[(w > 5500) & (w < 5520)] *= 0.8                                                  # 20% deep absorption
    f[(w > 5700) & (w < 5706)] += 300.0                                                # an emission line
    f[400] = -50.0                                                                     # one bad pixel
    d = S.dropouts(w, f, e, np.ones(w.size, bool))
    assert d[(w > 5302) & (w < 5328)].all()
    assert not d[(w > 5490) & (w < 5530)].any() and not d[(w > 5690) & (w < 5716)].any()
    assert not d[400]                                                                  # runs only
