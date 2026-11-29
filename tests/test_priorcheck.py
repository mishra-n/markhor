"""markhor.priorcheck: is a posterior the data's or the prior's?"""

import json

import numpy as np
import pytest

from markhor import priorcheck as P


def rng():
    return np.random.RandomState(11)


def test_a_narrow_posterior_inside_the_box_is_measured():
    res = P.classify(rng().normal(1.0, 0.05, 20000), 0.0, 2.0)
    assert res["kind"] == "measured" and res["width_ratio"] < 0.1
    assert res["mass_lo"] == 0.0 and res["mass_hi"] == 0.0
    assert P.quote(res).startswith("1.00 +0.05 -0.05")


def test_the_prior_handed_back_is_unconstrained():
    res = P.classify(rng().uniform(0.0, 2.0, 20000), 0.0, 2.0)
    assert res["kind"] == "unconstrained" and res["width_ratio"] == pytest.approx(1.0, abs=0.03)
    assert "not measured" in P.quote(res)


def test_a_pile_at_a_physical_bound_is_a_limit_with_the_bound_named():
    x = np.abs(rng().normal(0.0, 0.3, 20000))          # dust attenuation consistent with zero
    res = P.classify(x, 0.0, 2.0, physical_lo=True)
    assert res["kind"] == "upper" and res["mass_lo"] > 0.05 and res["mass_hi"] == 0.0
    assert res["open_lo"] and not res["open_hi"] and res["at_physical_lo"]
    assert P.quote(res) == "< {:.2f} (95%); cannot be below 0".format(np.percentile(x, 95))
    assert P.side_text(res, "lo").startswith("at its physical bound") and P.side_text(res, "hi") == "closed by the data"
    y = 2.0 - x
    res = P.classify(y, 0.0, 2.0, physical_hi=True)
    assert res["kind"] == "lower" and P.quote(res).startswith("> ") and "cannot be above 2" in P.quote(res)


def test_a_pile_at_a_chosen_bound_gives_a_limit_that_follows_the_bound():
    """The same pile against an edge somebody chose: move the edge and the limit moves, so the
    limit is not the data's."""
    x = np.abs(rng().normal(0.0, 0.3, 20000))
    res = P.classify(x, 0.0, 2.0)
    assert res["kind"] == "upper_prior" and "not measured" in P.quote(res)
    assert any("limit itself moves" in why for why in res["why_lo"])
    res = P.classify(2.0 - x, 0.0, 2.0)
    assert res["kind"] == "lower_prior"
    # a noise factor sitting on its floor of 1 (flat in log on [1, 10])
    res = P.classify(1.0 + np.abs(rng().normal(0.0, 0.002, 20000)), 1.0, 10.0, log=True)
    assert res["kind"] == "upper_prior"


def test_a_side_with_little_mass_at_the_bound_is_a_limit_that_may_be_quoted():
    """A posterior that leans on a chosen bound without piling up there: open on that side, but the
    limit on the other side hardly moves when the bound does."""
    x = rng().normal(0.45, 0.30, 40000)
    x = x[(x > 0.0) & (x < 2.0)]
    res = P.classify(x, 0.0, 2.0)
    assert res["kind"] == "upper" and res["open_lo"] and not res["at_physical_lo"]
    assert P.quote(res) == "< {:.2f} (95%)".format(np.percentile(x, 95))


def test_a_closed_but_wide_posterior_is_prior_shaped():
    x = rng().normal(1.0, 0.42, 20000)
    x = x[(x > 0.0) & (x < 2.0)]
    res = P.classify(x, 0.0, 2.0)
    assert res["mass_lo"] < 0.05 and res["mass_hi"] < 0.05
    assert res["kind"] == "prior_shaped" and res["width_ratio"] > 0.5
    assert "prior" in P.quote(res)


def test_a_posterior_that_has_not_fallen_off_at_the_bound_is_open_there():
    """Less than 5% of the posterior is next to the lower bound, but its density there is still more
    than a quarter of its peak: the bound, not the data, ends it."""
    r = rng()
    body = r.normal(1.0, 0.45, 40000)
    x = np.concatenate([r.uniform(0.0, 0.2, 480), body[(body > 0.2) & (body < 2.0)][:9520]])
    res = P.classify(x, 0.0, 2.0)
    assert res["mass_lo"] < P.OPEN_MASS and res["density_lo"] > P.OPEN_DENSITY
    assert res["open_lo"] and any("density" in why for why in res["why_lo"])
    assert res["kind"] != "measured"
    # the same body without the shelf at the bound falls off before it gets there
    clean = P.classify(body[(body > 0.0) & (body < 2.0)], 0.0, 2.0)
    assert clean["density_lo"] < P.OPEN_DENSITY and not clean["open_lo"]


def test_a_narrow_posterior_next_to_a_bound_is_still_measured():
    """The edge window shrinks to the posterior's own width, so a sharp peak near a bound is not
    mistaken for a limit."""
    res = P.classify(rng().normal(0.15, 0.01, 20000), 0.0, 2.0)
    assert res["kind"] == "measured"


def test_log_priors_are_checked_in_log():
    x = 10.0 ** rng().uniform(-4.0, np.log10(15.0), 20000)
    assert P.classify(x, 1e-4, 15.0, log=True)["kind"] == "unconstrained"
    # the same samples against a linear box look like a pile at zero
    linear = P.classify(x, 1e-4, 15.0, log=False)
    assert linear["open_lo"] and linear["mass_lo"] > 0.5
    y = 10.0 ** rng().normal(0.3, 0.05, 20000)
    assert P.classify(y, 1e-4, 15.0, log=True)["kind"] == "measured"


def test_a_log_prior_posterior_as_wide_as_the_prior_in_the_value_is_prior_shaped():
    """An age of 2-6 Gyr under a prior flat in log on 0.0001-10 Gyr: narrow in log, but it spans most
    of what the prior spans in Gyr, so the interval depends on the prior being flat in log."""
    r = rng()
    age = r.normal(3.6, 1.2, 40000)
    age = age[(age > 1.2) & (age < 6.5)]
    res = P.classify(age, 1e-4, 10.05, log=True, physical_hi=True)
    assert not res["open_lo"] and not res["open_hi"]
    assert res["width_ratio"] < 0.2 and res["width_ratio_linear"] > 0.5
    assert res["kind"] == "prior_shaped" and "flat in log" in P.quote(res)
    sharp = P.classify(r.normal(3.0, 0.2, 20000), 1e-4, 10.05, log=True, physical_hi=True)
    assert sharp["kind"] == "measured" and sharp["width_ratio_linear"] < 0.2


def test_bad_input():
    with pytest.raises(ValueError):
        P.classify([1.0, 2.0], 0.0, 3.0)
    with pytest.raises(ValueError):
        P.classify(rng().uniform(0, 1, 100), 1.0, 1.0)


def test_sed_parameters_reads_the_boxes():
    boxes = P.sed_parameters({
        "exponential": {"age": [0.0001, 15.0], "age_prior": "log_10", "tau": [0.01, 5.0],
                        "massformed": [2.0, 13.0], "metallicity": [0.01, 1.2]},
        "dust": {"type": "Calzetti", "Av": [0.0, 2.0]},
        "redshift": 0.3,
    })
    assert boxes["exponential:age"] == (0.0001, 15.0, True)
    assert boxes["exponential:tau"] == (0.01, 5.0, False)
    assert boxes["dust:Av"] == (0.0, 2.0, False)
    assert "redshift" not in boxes and "dust:type" not in boxes


# ---------------------------------------------------------------------------
# a whole fit: the other parameters' bounds
# ---------------------------------------------------------------------------

def joint():
    """tau piles up at its upper bound of 5; the age's old tail exists only with tau up there."""
    r = rng()
    tau = 5.0 - np.abs(r.normal(0.0, 1.2, 30000))
    tau = tau[tau > 0.5][:20000]
    age = 6.0 + 1.2 * (tau - 4.0) + r.normal(0.0, 0.25, tau.size)
    mass = r.normal(9.3, 0.1, tau.size)
    return {"tau": tau, "age": age, "mass": mass}


def test_a_tail_held_up_by_another_parameters_bound_is_open():
    samples = joint()
    priors = {"tau": P.make_prior(0.01, 5.0), "age": P.make_prior(0.1, 20.0), "mass": P.make_prior(2.0, 13.0)}
    alone = P.classify(samples["age"], 0.1, 20.0)
    assert alone["kind"] == "measured"                      # nothing happens at the age's own bounds
    res = P.check(samples, priors)
    assert list(res) == ["tau", "age", "mass"]
    assert res["tau"]["kind"].startswith("lower")
    assert res["age"]["kind"] == "lower" and not res["age"]["at_physical_hi"]
    assert any("tau at its upper bound" in why for why in res["age"]["why_hi"])
    assert res["mass"]["kind"] == "measured"
    # a physical bound of another parameter does not count against this one
    priors["tau"] = P.make_prior(0.01, 5.0, physical_hi=True)
    assert P.check(samples, priors)["age"]["kind"] == "measured"


def test_derived_quantities_are_checked_against_the_parameters_bounds():
    samples = joint()
    priors = {"tau": P.make_prior(0.01, 5.0), "mass": P.make_prior(2.0, 13.0)}
    derived = {"rate": 0.5 * samples["tau"] + rng().normal(0.0, 0.05, samples["tau"].size),
               "logmass": samples["mass"] - 0.25}
    res = P.check({k: samples[k] for k in priors}, priors, derived=derived)
    assert res["rate"]["derived"] and res["rate"]["kind"] == "lower" and res["rate"]["prior"] is None
    assert res["logmass"]["kind"] == "measured" and P.quote(res["logmass"]).startswith("9.05 +0.10 -0.10")
    text = P.format_table(res)
    assert "rate (derived)" in text and "closed by the data" in text
    with pytest.raises(ValueError):
        P.check({"tau": samples["tau"], "mass": samples["mass"][:100]}, priors)


def test_a_gaussian_prior_is_judged_by_its_width():
    narrow = P.classify(rng().normal(1.14, 0.02, 20000), -3.0, 3.0, gaussian=(1.0, 8.0))
    assert narrow["kind"] == "measured" and narrow["width_ratio"] < 0.01 and narrow["prior_flat_in"] == "gaussian"
    back = P.classify(rng().normal(0.0, 0.5, 20000), -10.0, 10.0, gaussian=(0.0, 0.5))
    assert back["kind"] == "prior_shaped" and back["width_ratio"] == pytest.approx(1.0, abs=0.05)


# ---------------------------------------------------------------------------
# bagpipes fits
# ---------------------------------------------------------------------------

FIT = {
    "exponential": {"age": [0.0001, 15.0], "age_prior": "log_10", "tau": [0.01, 5.0],
                    "massformed": [2.0, 13.0], "metallicity": [0.01, 1.2]},
    "dust": {"type": "Calzetti", "Av": [0.0, 2.0]},
    "calib": {"type": "polynomial_bayesian", "0": [-3.0, 3.0], "0_prior": "Gaussian", "0_prior_mu": 1.0,
              "0_prior_sigma": 8.0},
    "redshift": 0.3,
}


def test_sed_priors_are_the_bounds_the_fit_had():
    as_written = P.sed_priors(FIT)
    assert as_written["exponential:age"]["hi"] == 15.0 and not as_written["exponential:age"]["physical_hi"]
    pri = P.sed_priors(FIT, z=0.3)
    age = pri["exponential:age"]
    assert age["hi"] == pytest.approx(P.age_of_universe_gyr(0.3)) and 10.0 < age["hi"] < 10.1
    assert age["physical_hi"] and age["log"] and "age of the universe" in age["note"]
    assert pri["dust:Av"]["physical_lo"] and not pri["dust:Av"]["physical_hi"]
    assert pri["exponential:tau"]["hi"] == 5.0 and not pri["exponential:tau"]["physical_hi"]
    assert pri["calib:0"]["gaussian"] == (1.0, 8.0)
    assert "redshift" not in pri and "dust:type" not in pri


def test_sed_check_reads_a_finished_fit(tmp_path):
    """An age posterior that runs up to the age of the universe is a lower limit, closed above by
    that physical bound and not by the 15 Gyr the box was written with."""
    r = rng()
    n = 4000
    age = 10.0 ** r.uniform(np.log10(0.8), np.log10(P.age_of_universe_gyr(0.3)), n)
    cols = {"calib:0": r.normal(1.1, 0.02, n), "dust:Av": np.abs(r.normal(0.0, 0.3, n)), "exponential:age": age,
            "exponential:massformed": r.normal(9.3, 0.1, n), "exponential:metallicity": r.normal(0.5, 0.05, n),
            "exponential:tau": r.normal(2.0, 0.2, n)}
    (tmp_path / "sed_fit").mkdir()
    (tmp_path / "sed_products").mkdir()
    (tmp_path / "sed_fit" / "fit_settings.json").write_text(json.dumps({"fit_instructions": FIT, "z": 0.3}))
    np.savez(str(tmp_path / "sed_products" / "sed_posteriors.npz"), params=np.column_stack(list(cols.values())),
             param_names=np.array(list(cols)), logmstar=cols["exponential:massformed"] - 0.25,
             logsfr=r.normal(-0.5, 0.1, n))
    res, priors = P.sed_check(tmp_path)
    assert list(res) == list(cols) + ["logmstar", "logsfr"]
    assert res["exponential:age"]["kind"] == "lower" and res["exponential:age"]["at_physical_hi"]
    assert "cannot be above 10.05" in P.quote(res["exponential:age"])
    assert res["dust:Av"]["kind"] == "upper" and res["dust:Av"]["at_physical_lo"]
    assert res["calib:0"]["kind"] == "measured" and res["exponential:massformed"]["kind"] == "measured"
    assert res["logmstar"]["derived"] and res["logmstar"]["kind"] == "measured"
    assert priors["exponential:age"]["physical_hi"]


def test_line_sfr_check_turns_a_floored_dust_correction_into_a_range(tmp_path):
    r = rng()
    n = 5000
    (tmp_path / "sfr").mkdir()

    def write(av):
        a_line = 0.8 * av
        logsfr = -0.6 + 0.4 * a_line + r.normal(0.0, 0.03, n)
        np.savez(str(tmp_path / "sfr" / "sfr_draws.npz"), av_gas=av, a_line=a_line, logsfr=logsfr)
        (tmp_path / "sfr" / "sfr.json").write_text(json.dumps(
            {"logsfr_line_kind": "value", "dust": {"av_gas": {"p16": 0.1, "p50": 0.3, "p84": 0.5}}}))
        return P.line_sfr_check(tmp_path)

    floored = write(np.clip(r.normal(0.3, 0.25, n), 0.0, None))      # a good share of the draws at zero
    assert floored["av"]["kind"] == "upper" and floored["av"]["at_physical_lo"]
    assert floored["kind"] == "range" and floored["low"] < -0.6 < floored["high"]
    assert floored["quote"].startswith("{:.2f} to {:.2f}".format(floored["low"], floored["high"]))
    clear = write(r.normal(1.5, 0.1, n))                              # far from the floor
    assert clear["av"]["kind"] == "measured" and clear["kind"] == "measured" and clear["low"] is None
    (tmp_path / "sfr" / "sfr.json").write_text(json.dumps({"logsfr_line_kind": "limit", "dust": {"method": "none"}}))
    none = P.line_sfr_check(tmp_path)
    assert none["av"] is None and none["kind"] == "limit"
