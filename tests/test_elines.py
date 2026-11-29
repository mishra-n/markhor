"""Emission lines inside bagpipes (markhor.sed.elines).

The numpy-only tests run anywhere; the ones that build bagpipes models skip without bagpipes.
"""

import ast
import copy

import numpy as np
import pytest

from markhor import lines as L
from markhor.config import MARKHOR_ROOT
from markhor.sed import elines

FILTERS = [str(MARKHOR_ROOT / "filters" / f) for f in
           ("decam_g.txt", "decam_r.txt", "decam_i.txt", "acs_wfc_f814w.txt", "decam_z.txt")]
Z = 0.57


def _summary(names, z=Z):
    flux = {"OIII_5008": 1.0e-16, "OIII_4960": 3.4e-17, "Hbeta": 3.0e-17, "Hgamma": 1.4e-17,
            "Hdelta": 6e-18, "NeIII_3869": 8e-18, "OII_3727": 2e-17, "OII_3729": 2.6e-17,
            "Halpha": 9e-17}
    return {"lines": list(names), "z": z,
            "line_flux": {n: {"p16": 0.9 * flux[n], "p50": flux[n], "p84": 1.1 * flux[n]} for n in names}}


NAMES = ["OII_3727", "OII_3729", "NeIII_3869", "Hdelta", "Hgamma", "Hbeta", "OIII_4960", "OIII_5008"]


def _block(names=NAMES, phot=()):
    summ = _summary(list(names) + list(phot))
    return elines.instructions(summ, list(names), list(phot), (10.0, 500.0), 0.002)


def _values(block, **over):
    """Model-component values: the middle of every range, then ``over``."""
    v = {}
    for k, x in block.items():
        v[k] = 0.5 * (x[0] + x[1]) if isinstance(x, tuple) else x
    for n in elines.structure(block)[0] + elines.structure(block)[1]:
        if "flux_" + n in v:
            v["flux_" + n] = _summary([n])["line_flux"][n]["p50"] / elines.FLUX_UNIT
    v.update(over)
    return v


# ---------------------------------------------------------------------------
# numpy only
# ---------------------------------------------------------------------------

def test_instructions_structure_and_roundtrip():
    block = _block(phot=["Halpha"])
    assert block["ties"] == "OIII_4960:OIII_5008"
    assert block["tie_OIII_4960"] == 2.98
    assert block["ratio_OII_3729_OII_3727"] == (0.35, 1.5)
    assert "flux_OIII_4960" not in block and "flux_OII_3729" not in block
    assert block["flux_Halpha_prior"] == "Gaussian"
    assert "flux_Hbeta_prior" not in block                       # uniform on the spectrum
    lo, hi = block["flux_Hbeta"]
    assert lo < 0 < 3.0 * 3e-17 / elines.FLUX_UNIT < hi
    # bagpipes stores str(fit_instructions) and eval()s it back
    assert ast.literal_eval(str({"lines": block}))["lines"] == block
    spec, phot, tied, ratios = elines.structure(block)
    assert phot == ["Halpha"] and "Halpha" not in spec
    assert tied == {"OIII_4960": ("OIII_5008", "tie_OIII_4960")}
    assert ratios == {"OII_3729": ("OII_3727", "ratio_OII_3729_OII_3727")}


def test_line_fluxes_ties_and_ratios():
    block = _block()
    v = _values(block, flux_OIII_5008=10.0, flux_OII_3727=2.0, ratio_OII_3729_OII_3727=1.3)
    f = elines.line_fluxes(v)
    assert list(f) == sorted(NAMES, key=L.rest_wavelength)
    assert np.isclose(f["OIII_4960"], 10.0e-17 / 2.98)
    assert np.isclose(f["OII_3729"], 2.6e-17)
    # per-sample arrays broadcast
    v["flux_Hbeta"] = np.array([1.0, 2.0])
    assert np.allclose(elines.line_fluxes(v)["Hbeta"], [1e-17, 2e-17])


@pytest.mark.parametrize("gap", [False, True])
def test_profile_conserves_flux(gap):
    wave = np.arange(7000.0, 8000.0, 1.25)
    lo, hi = elines.midpoint_edges(wave)
    keep = np.ones(wave.size, dtype=bool)
    if gap:                       # a masked stretch next to the line: true edges are kept
        keep[(wave > 7520) & (wave < 7560)] = False
    centre, st = 7510.3, 1.1
    prof = elines.profile(lo[keep], hi[keep], [2.0], [centre], [st])
    total = np.sum(prof * (hi[keep] - lo[keep]))
    from scipy.special import ndtr
    lost = 2.0 * (ndtr((7560 - 1.25 / 2 - centre) / st) - ndtr((7520 + 1.25 / 2 - centre) / st)) if gap else 0.0
    assert np.isclose(total, 2.0 - lost, rtol=1e-6)


def test_plan_splits_by_wave_range():
    summ = _summary(["Hbeta", "OIII_5008", "Halpha"], z=0.3)
    spec, phot = elines.plan(summ, [5000.0, 7000.0])
    assert spec == ["Hbeta", "OIII_5008"] and phot == ["Halpha"]
    assert elines.plan(summ, None) == (["Hbeta", "OIII_5008", "Halpha"], [])


# ---------------------------------------------------------------------------
# bagpipes
# ---------------------------------------------------------------------------

def _components(block=None):
    comp = {"redshift": Z,
            "exponential": {"age": 1.0, "tau": 0.5, "massformed": 9.0, "metallicity": 0.4},
            "dust": {"type": "Calzetti", "Av": 0.3}}
    if block is not None:
        comp["lines"] = _values(block)
    return comp


def test_patch_adds_lines_to_spectrum_and_photometry():
    bagpipes = pytest.importorskip("bagpipes")
    block = _block()
    spec_wavs = np.arange(4800.0, 9300.0, 1.25)
    plain = bagpipes.model_galaxy(_components(), filt_list=FILTERS, spec_wavs=spec_wavs,
                                  spec_units="ergscma", phot_units="ergscma")
    with elines.LinePatch():
        mg = bagpipes.model_galaxy(_components(block), filt_list=FILTERS, spec_wavs=spec_wavs,
                                   spec_units="ergscma", phot_units="ergscma")
    comp = _components(block)["lines"]
    fluxes = elines.line_fluxes(comp)
    names = list(fluxes)
    f = np.array([fluxes[n] for n in names])
    # the stellar part is untouched
    assert np.array_equal(mg.spectrum_full, plain.spectrum_full)
    # spectrum: the added flux integrates to the total line flux
    lo, hi = elines.midpoint_edges(spec_wavs)
    added = mg.spectrum[:, 1] - plain.spectrum[:, 1]
    assert np.isclose(np.sum(added * (hi - lo)), f.sum(), rtol=1e-5)
    # photometry: F lam T / int lam T dlam, against direct integration of the Gaussians
    c_vac = elines.centres_vac(names, Z, comp["dz"])
    c_model = np.atleast_1d(L.vac_to_model(c_vac, Z))
    st = elines.sigma_tot(c_vac, comp["sigma_v"])
    grid = np.linspace(3000.0, 11000.0, 400001)
    gauss = sum(fi * np.exp(-0.5 * ((grid - c) / s) ** 2) / (np.sqrt(2 * np.pi) * s)
                for fi, c, s in zip(f, c_model, st))
    for i, path in enumerate(FILTERS):
        curve = np.loadtxt(path)
        t = np.interp(grid, curve[:, 0], curve[:, 1], left=0, right=0)
        expect = np.trapz(gauss * grid * t, grid) / np.trapz(grid * t, grid)
        got = mg.photometry[i] - plain.photometry[i]
        assert np.isclose(got, expect, rtol=0.02, atol=1e-3 * abs(plain.photometry[i])), path


def test_patch_restored_and_noop_without_lines():
    bagpipes = pytest.importorskip("bagpipes")
    import sys
    cls = sys.modules["bagpipes.models.model_galaxy"].model_galaxy
    orig = cls.update
    spec_wavs = np.arange(4800.0, 9300.0, 1.25)
    plain = bagpipes.model_galaxy(_components(), filt_list=FILTERS, spec_wavs=spec_wavs)
    with elines.LinePatch():
        assert cls.update is not orig
        same = bagpipes.model_galaxy(_components(), filt_list=FILTERS, spec_wavs=spec_wavs)
        with pytest.raises(RuntimeError):
            elines.LinePatch().__enter__()
    assert cls.update is orig
    assert np.array_equal(same.spectrum, plain.spectrum)
    assert np.array_equal(same.photometry, plain.photometry)


def test_lnlike_prefers_true_line_flux():
    """A synthetic galaxy (stellar model + lines + noise): bagpipes' likelihood, with the
    patch, peaks at the injected Hbeta flux."""
    bagpipes = pytest.importorskip("bagpipes")
    block = _block()
    truth = _components(block)
    spec_wavs = np.arange(4800.0, 9300.0, 1.25)
    with elines.LinePatch():
        mg = bagpipes.model_galaxy(copy.deepcopy(truth), filt_list=FILTERS, spec_wavs=spec_wavs,
                                   spec_units="ergscma", phot_units="ergscma")
        rng = np.random.default_rng(1)
        err_s = np.full(spec_wavs.size, 0.02 * np.median(mg.spectrum[:, 1]))
        spec = np.column_stack([spec_wavs, mg.spectrum[:, 1] + rng.normal(0, err_s), err_s])
        phot = np.column_stack([mg.photometry, 0.03 * mg.photometry])
        galaxy = bagpipes.galaxy("synthetic", lambda _id: (spec, phot), filt_list=FILTERS,
                                 spec_units="ergscma", phot_units="ergscma")
        fi = copy.deepcopy(truth)
        fi["lines"] = dict(block)
        fi["lines"]["sigma_v"] = truth["lines"]["sigma_v"]
        fi["lines"]["dz"] = truth["lines"]["dz"]
        import sys
        fm = sys.modules["bagpipes.fitting.fitted_model"].fitted_model(galaxy, fi)
        params = list(fm.params)
        x = np.array([truth["lines"][p.split(":")[1]] for p in params])
        j = params.index("lines:flux_Hbeta")
        scan = np.linspace(0.5, 1.5, 21) * x[j]
        ll = []
        for v in scan:
            xx = x.copy()
            xx[j] = v
            ll.append(fm.lnlike(xx))
    best = scan[int(np.argmax(ll))]
    assert abs(best / x[j] - 1.0) < 0.06


def test_calib_lines_bagpipes_draws_keep_samples_together():
    from markhor.stages.calib_lines import bagpipes_draws
    rng = np.random.default_rng(0)
    n = 50
    sl = {"flux": rng.normal(1e-16, 1e-17, (n, 2))}
    coefs = np.column_stack([rng.normal(1.0, 0.05, n), rng.normal(0.0, 0.02, n)])
    d = bagpipes_draws(sl, coefs, [5000.0, 9000.0], np.array([6000.0, 8000.0]), 200, 42)
    assert np.array_equal(d["chain_index"], d["calib_index"])
    assert np.allclose(d["flux"], sl["flux"][d["chain_index"]])
    assert np.allclose(d["flux_raw"] * d["calib"], d["flux"])
    with pytest.raises(ValueError):
        bagpipes_draws(sl, coefs[:10], [5000.0, 9000.0], np.array([6000.0]), 10, 1)
