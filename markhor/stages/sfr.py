"""sfr: line SFR (auto recipe and dust correction) and the offset from the main sequence.

Recipe (cfg.sfr.recipe): Halpha if it is among the calibrated lines, else Hbeta
(markhor.sfr for the conversions).

Dust (cfg.sfr.dust), applied per draw of calib_lines/line_posteriors.npz:
  balmer  E(B-V) from the recipe line and a second, untied Balmer line among
          cfg.sfr.decrement_lines (Halpha when the recipe is Hbeta, else Hbeta, then Hgamma,
          then Hdelta; Hdelta is left out by default), against the Case B ratios
          of markhor.lines.CASE_B. A_V,gas = 4.05 E(B-V), floored at 0 per draw: a decrement
          below Case B is noise, not negative attenuation (Boogaard et al. 2018 set negative
          optical depths to zero the same way).
  sed     A_V of the bagpipes fit. bagpipes attenuates nebular lines with eta x A_V on the
          same Calzetti curve as the stars (eta = 1 unless the dust fit_instructions set it),
          so A_V,gas = eta A_V,SED.
  none    no correction (what the pre-markhor analysis did).
  auto    balmer if the second line has S/N >= cfg.sfr.min_snr_decrement, else none: the
          gas attenuation is not assumed from the stars (no A_V,gas = eta A_V,SED), so the
          uncorrected line SFR is a lower limit.

Kind of the line SFR (sfr.json ``logsfr_line_kind``, and ``delta_ms_kind`` alike):
  value          dust-corrected (balmer, or an explicit sed) and the line detected
  upper_limit    dust-corrected and the line below cfg.sfr.min_snr_line: logsfr_line_limit
  lower_limit    no dust correction (dust none) and the line detected: logsfr_line holds the
                 uncorrected SFR, which dust can only raise
  unconstrained  no dust correction and the line undetected: logsfr_line_limit is kept for
                 reference (flag ``not_a_limit``) but bounds nothing, as dust could raise it

S/N: every S/N decision (the decrement's second line, the upper limit, the reddening flag)
is made on the measured fluxes (line_posteriors.npz flux_uncorrected), not on the fluxes
with calib_lines' stellar absorption added, which would make weak lines look detected.

Reddening: sfr.json ``reddening`` reports the gas E(B-V) from Halpha/Hbeta whenever both are
fitted and untied, whichever dust the SFR used (the ratio, E(B-V) and A_V unfloored, the
lines' S/N and a flag: ok | low_snr | unphysical; see ``reddening``).

bagpipes quantities (A_V, M*) are taken per draw from the posterior sample whose calibration
the draw used (line_posteriors.npz calib_index), when sed_posteriors.npz has one row per
calibration sample. Otherwise they are drawn independently (seeded), or from a two-piece
normal through the sed_summary.json percentiles.

cfg.sfr.extra_scatter_dex is added in quadrature to both sides of the line SFR and of its
main-sequence offset.

sfr_draws.npz keeps the per-draw arrays behind sfr.json, row by row with
calib_lines/line_posteriors.npz (the ism stage dust-corrects with them):
    av_gas      (n,) A_V of the gas (0 for dust none; nan where a decrement is invalid)
    a_line      (n,) attenuation of the recipe line [mag]
    logsfr      (n,) log SFR of the recipe line, dust-corrected, without extra_scatter_dex
    logmstar    (n,) log M* per draw (the sfr.json pairing; the p50 if there is none)
    logsfr_ms   (n,) main-sequence log SFR at that mass;  delta_ms = logsfr - logsfr_ms
    calib_index, chain_index  (n,) copied from line_posteriors.npz (-1 if absent there)
    method, recipe, line      the dust method used, recipe (lower case) and recipe line
    extra_scatter_dex, n_draws
Writing it draws no random numbers, so sfr.json does not depend on it.
"""

import numpy as np

from markhor import sfr as S
from markhor.lines import rest_wavelength

AV_KEYS = ("av", "Av", "dust:Av")
LOGM_KEYS = ("logmstar", "stellar_mass")
LOGSFR_KEYS = ("logsfr",)


def _first_key(d, keys):
    for k in keys:
        if d is not None and k in d:
            return k
    return None


class SedDraws(object):
    """Per-draw bagpipes quantities aligned with the line draws.

    Every quantity uses the same posterior-sample index per draw: the calibration sample of
    the draw when sed_posteriors.npz has one row per calibration sample, else one seeded
    random index array. A quantity missing from sed_posteriors.npz is drawn from a two-piece
    normal through its sed_summary.json percentiles.
    """

    def __init__(self, summary, posteriors, calib_index, n_calib, n_draws, rng, log):
        self.summary = summary
        self.n = n_draws
        self.pairing = {}
        self._post = posteriors or {}
        self._rng = rng
        self._log = log
        self._index = None
        self._mode = None
        used = [_first_key(self._post, keys) for keys in (AV_KEYS, LOGM_KEYS, LOGSFR_KEYS)]
        self._post = {k: np.asarray(self._post[k], dtype=float).ravel() for k in used if k}
        sizes = sorted({v.size for v in self._post.values()})
        if len(sizes) > 1:
            log.warning("sed_posteriors.npz %s differ in length %s; using sed_summary.json",
                        sorted(self._post), sizes)
            self._post = {}
        elif sizes:
            if calib_index is not None and sizes[0] == n_calib:
                self._index, self._mode = np.asarray(calib_index), "calib_index"
            else:
                self._index, self._mode = rng.integers(0, sizes[0], size=n_draws), "independent"
                log.info("sed_posteriors.npz has %d rows, calib_samples.npz %s: SED quantities "
                         "are drawn independently of the calibration", sizes[0], n_calib)

    def get(self, name, keys):
        key = _first_key(self._post, keys)
        if key is not None:
            self.pairing[name] = self._mode
            return self._post[key][self._index]
        p = self.summary.get(name)
        if isinstance(p, dict) and all(k in p for k in ("p16", "p50", "p84")):
            self.pairing[name] = "summary"
            return S.split_normal_draws(p, self.n, self._rng)
        self.pairing[name] = None
        return None


def dust_correction(method, recipe_line, lines, flux, sed, cfg_sfr, tied_to, eta, log, snr_flux=None):
    """(A_V,gas per draw, dust record for sfr.json).

    The second line is chosen on the S/N of ``snr_flux`` (the measured fluxes, before the
    stellar-absorption correction, which adds flux but no information); the decrement
    itself uses ``flux``.
    """
    if method not in ("auto", "balmer", "sed", "none"):
        raise ValueError("sfr.dust must be auto, balmer, sed or none (got {!r})".format(method))
    requested = method
    allowed = list(cfg_sfr.decrement_lines or [])
    snr_flux = flux if snr_flux is None else snr_flux
    snrs = {name: float(S.snr(snr_flux[:, lines.index(name)]))
            for name in S.decrement_candidates(recipe_line, lines, tied_to) if name in allowed}
    second = None
    if method in ("auto", "balmer"):
        good = [n for n, v in snrs.items() if v >= cfg_sfr.min_snr_decrement]
        if good:
            second = good[0]
        elif method == "balmer" and snrs:
            second = list(snrs)[0]
            log.warning("sfr.dust balmer: %s has S/N %.1f < %.1f, used anyway",
                        second, snrs[second], cfg_sfr.min_snr_decrement)
        elif method == "balmer":
            raise ValueError("sfr.dust balmer needs a second, untied Balmer line besides {} "
                             "(lines: {})".format(recipe_line, lines))
    av_sed = None
    if method == "sed":
        av_sed = sed.get("av", AV_KEYS)
        if av_sed is None and method == "sed":
            raise ValueError("sfr.dust sed: sed_products has no A_V")
    if method == "auto":
        method = "balmer" if second else "none"
        if method == "none":
            log.warning("sfr.dust auto: no usable Balmer decrement (second line S/N < %.1f); no "
                        "dust correction -- the line SFR is a lower limit",
                        cfg_sfr.min_snr_decrement)

    record = {"method": method, "requested": requested, "law": "calzetti",
              "r_v": S.R_V_CALZETTI, "av_gas": None, "decrement": None,
              "snr_candidates": snrs, "min_snr_decrement": float(cfg_sfr.min_snr_decrement),
              "decrement_lines": allowed}
    if method == "none":
        record["note"] = ("no dust correction: the gas attenuation is not assumed from the SED, "
                          "so the line SFR is a lower limit" if requested == "auto" else
                          "no dust correction (sfr.dust none): the line SFR is a lower limit")
        return np.zeros(flux.shape[0]), record
    if method == "sed":
        av = np.clip(np.asarray(av_sed, dtype=float), 0.0, None) * eta
        record["av_gas"] = S.pct(av)
        record["av_sed_pairing"] = sed.pairing.get("av")
        record["eta"] = eta
        record["assumption"] = ("bagpipes attenuates nebular lines by eta x A_V on the stellar "
                                "Calzetti curve, so A_V,gas = eta x A_V,SED (eta = {})".format(eta))
        return av, record
    ebv, ratio = S.ebv_from_decrement(flux[:, lines.index(recipe_line)],
                                      flux[:, lines.index(second)], recipe_line, second)
    av_raw = S.R_V_CALZETTI * ebv
    finite = np.isfinite(av_raw)
    av = np.where(finite, np.clip(av_raw, 0.0, None), np.nan)
    red, blue = sorted([recipe_line, second], key=rest_wavelength, reverse=True)
    record["av_gas"] = S.pct(av)
    record["decrement"] = {
        "lines": [red, blue], "snr": snrs[second],
        "ratio_obs": S.pct(ratio), "ratio_case_b": S.case_b_ratio(red, blue),
        "ebv_unfloored": S.pct(ebv), "av_unfloored": S.pct(av_raw),
        "frac_floored": float(np.mean(av_raw[finite] < 0)) if finite.any() else None,
        "frac_invalid": float(np.mean(~finite)),
    }
    return av, record


def reddening(lines, flux, tied_to, min_snr, snr_flux=None, extrapolated=()):
    """The gas reddening from Halpha/Hbeta, whenever both lines are fitted and untied --
    whichever dust correction the SFR used (dust_correction).

    The draws' ratio F(Halpha)/F(Hbeta) (calibrated, absorption-corrected as calib_lines
    wrote them) against Case B, E(B-V) on the Calzetti curve (markhor.sfr.ebv_from_decrement),
    unfloored, and A_V = 4.05 E(B-V). flag: ``low_snr`` when either line's measured S/N
    (``snr_flux``, before the absorption correction; default ``flux``) is below ``min_snr``
    (sfr.min_snr_decrement), else ``unphysical`` when the ratio's p84 is below Case B, else
    ``ok``; ``+extrapolated`` is appended when either line's calibration is extrapolated past
    the fitted spectrum (``extrapolated``: the lines outside the calib domain), e.g. Halpha
    beyond a bagpipes.wave_range that stops short of it. None without both lines.
    """
    if any(n not in lines or tied_to.get(n) for n in ("Halpha", "Hbeta")):
        return None
    fa = flux[:, lines.index("Halpha")]
    fb = flux[:, lines.index("Hbeta")]
    ebv, ratio = S.ebv_from_decrement(fa, fb, "Halpha", "Hbeta")
    case_b = S.case_b_ratio("Halpha", "Hbeta")
    finite = np.isfinite(ratio)
    snr_flux = flux if snr_flux is None else snr_flux
    snrs = {"Halpha": float(S.snr(snr_flux[:, lines.index("Halpha")])),
            "Hbeta": float(S.snr(snr_flux[:, lines.index("Hbeta")]))}
    rp = S.pct(ratio)
    if not min(snrs.values()) >= min_snr:
        flag = "low_snr"
    elif rp is None or rp["p84"] < case_b:
        flag = "unphysical"
    else:
        flag = "ok"
    outside = [n for n in ("Halpha", "Hbeta") if n in set(extrapolated)]
    if outside:
        flag += "+extrapolated"
    return {
        "lines": ["Halpha", "Hbeta"], "law": "calzetti", "r_v": S.R_V_CALZETTI,
        "ratio": rp, "ratio_case_b": case_b,
        "ebv": S.pct(ebv), "av": S.pct(S.R_V_CALZETTI * ebv),
        "snr": snrs, "min_snr": float(min_snr),
        "p_below_case_b": float(np.mean(ratio[finite] < case_b)) if finite.any() else None,
        "frac_invalid": float(np.mean(~finite)),
        "calib_extrapolated": outside,
        "flag": flag,
    }


def calib_extrapolated(post, lines):
    """Lines whose calibration factor calib_lines evaluated outside the calibration's domain
    (the fitted spectrum's first and last pixel); none for an identity calibration."""
    if "domain" not in post or "wave_obs_vac" not in post:
        return []
    lo, hi = (float(x) for x in np.asarray(post["domain"]))
    calib = np.asarray(post.get("calib", np.ones(1)), dtype=float)
    if hi - lo < 100.0 or np.all(calib == 1.0):
        return []
    wave = np.asarray(post["wave_obs_vac"], dtype=float)
    return [n for n, w in zip(lines, wave) if not lo <= w <= hi]


def _bagpipes_eta(cfg, log):
    """bagpipes' birth-cloud factor on A_V for the nebular lines (1 unless set)."""
    dust = (cfg.raw["bagpipes"].get("fit_instructions") or {}).get("dust") or {}
    eta = dust.get("eta", 1.0)
    if isinstance(eta, (list, tuple)):
        log.warning("bagpipes dust eta is fitted; the SED dust correction assumes eta = 1")
        return 1.0
    return float(eta)


def run(ctx):
    cfg = ctx.cfg
    scfg = cfg.sfr
    with np.load(str(ctx.require("calib_lines", "posteriors")), allow_pickle=False) as d:
        post = {k: d[k] for k in d.files}
    lines = [str(x) for x in post["lines"]]
    flux = np.asarray(post["flux"], dtype=float)
    # S/N decisions (decrement line, upper limit, reddening flag) use the measured fluxes:
    # the stellar-absorption correction of calib_lines adds flux but no information.
    flux_meas = np.asarray(post["flux_uncorrected"], dtype=float) if "flux_uncorrected" in post else flux
    loglum = np.asarray(post["loglum"], dtype=float)
    n = flux.shape[0]
    tied = [str(x) for x in post["tied_to"]] if "tied_to" in post else [""] * len(lines)
    tied_to = dict(zip(lines, tied))

    summary = ctx.read_json("sed_products", "summary")
    posteriors = None
    p = ctx.optional("sed_products", "posteriors")
    if p is not None:
        with np.load(str(p), allow_pickle=False) as d:
            posteriors = {k: d[k] for k in d.files}
    # A stream distinct from calib_lines' pairing draws (same config seed).
    rng = np.random.default_rng([int(cfg.calib_lines.seed), 1])
    sed = SedDraws(summary, posteriors, post.get("calib_index"),
                   int(post["n_calib"]) if "n_calib" in post else None, n, rng, ctx.log)

    if str(scfg.recipe) == "auto" and not any(b in lines for b in ("Halpha", "Hbeta", "Hgamma", "Hdelta")):
        # e.g. a slit spectrum whose Halpha falls in the telluric A band and Hbeta outside its range
        return no_balmer_line(ctx, cfg, scfg, post, lines, summary, sed, n)
    line = S.choose_recipe(lines, scfg.recipe)
    av, dust = dust_correction(scfg.dust, line, lines, flux, sed, scfg, tied_to,
                               _bagpipes_eta(cfg, ctx.log), ctx.log, snr_flux=flux_meas)
    red = reddening(lines, flux, tied_to, float(scfg.min_snr_decrement), snr_flux=flux_meas,
                    extrapolated=calib_extrapolated(post, lines))
    if red is not None:
        ctx.log.info("Halpha/Hbeta %s (Case B %.2f): E(B-V)_gas %s [%s; S/N %.1f, %.1f]",
                     _fmt(red["ratio"]), red["ratio_case_b"], _fmt(red["ebv"]), red["flag"],
                     red["snr"]["Halpha"], red["snr"]["Hbeta"])
    a_line = S.line_attenuation(line, av)
    dust["a_line"] = S.pct(a_line)
    logl = loglum[:, lines.index(line)]
    logsfr = S.log_sfr(logl, line, scfg.log_c_halpha, a_line)
    logsfr_meas = S.pct(logsfr)
    extra = float(scfg.extra_scatter_dex or 0.0)
    line_flux = flux[:, lines.index(line)]
    line_snr = float(S.snr(flux_meas[:, lines.index(line)]))
    limit = None
    corrected = dust["method"] != "none"
    detected = bool(np.isfinite(line_snr) and line_snr >= float(scfg.min_snr_line))
    kind = ("value" if detected else "upper_limit") if corrected else \
        ("lower_limit" if detected else "unconstrained")
    if not detected:
        from markhor.cosmo import flux_to_luminosity
        unit = float(np.log10(np.asarray(flux_to_luminosity(ctx.cosmo, cfg.z, np.array([1.0])), dtype=float)[0]))
        limit = S.sfr_upper_limit(line_flux, logl, line, scfg.log_c_halpha, a_line, float(scfg.limit_nsigma),
                                  dist=unit)
        limit["line_snr"] = line_snr
        if corrected:
            ctx.log.warning("%s S/N %.2f < %.1f: the line SFR is a %.0f-sigma upper limit, log SFR "
                            "< %.3f", line, line_snr, float(scfg.min_snr_line),
                            float(scfg.limit_nsigma), limit["logsfr"])
        else:
            limit["not_a_limit"] = True
            ctx.log.warning("%s S/N %.2f < %.1f and no dust correction: the line SFR is "
                            "unconstrained (uncorrected %.0f-sigma limit %.3f bounds nothing)",
                            line, line_snr, float(scfg.min_snr_line), float(scfg.limit_nsigma),
                            limit["logsfr"])
    elif not corrected:
        ctx.log.info("no dust correction: log SFR(%s) > %s (a lower limit)", line,
                     _fmt(logsfr_meas))

    ms = S.main_sequence_params(scfg.main_sequence)
    logm = summary["logmstar"]
    logsfr_ms, sigma = S.main_sequence(logm["p50"], cfg.z, scfg.main_sequence)
    logm_draws = sed.get("logmstar", LOGM_KEYS)
    if logm_draws is None:
        logm_draws = np.full(n, logm["p50"])
    ms_draws = S.main_sequence(logm_draws, cfg.z, scfg.main_sequence)[0]
    delta = logsfr - ms_draws
    logsfr_sed_draws = sed.get("logsfr", LOGSFR_KEYS)
    if logsfr_sed_draws is not None and sed.pairing.get("logsfr") != "summary":
        delta_sed = S.pct(logsfr_sed_draws - ms_draws)
    else:
        delta_sed = S.shift(summary.get("logsfr"), -logsfr_ms)

    if not flux_scale_measured(ctx):
        # a slit spectrum whose lines have no flux scale (markhor.sed.slitcal): the ratios (dust,
        # reddening) hold, the luminosity does not
        ctx.log.warning("the line fluxes have no absolute scale (slit continuum too faint for EWs): "
                        "no line SFR, the SED values only")
        kind, limit = "no_flux_scale", None
        logsfr_meas = None
        logsfr = np.full(n, np.nan)
        delta = np.full(n, np.nan)
    out = {
        "recipe": line.lower(), "line": line,
        "log_c": S.log_c_line(line, scfg.log_c_halpha),
        "log_c_halpha": float(scfg.log_c_halpha),
        "calibration": "Kennicutt & Evans 2012 (Kroupa IMF); lines other than Halpha via "
                       "Case B ratios (markhor.lines.CASE_B)",
        "dust": dust,
        "reddening": red,
        "loglum_line": S.pct(logl) if kind != "no_flux_scale" else None,
        "loglum_line_corr": S.pct(logl + 0.4 * a_line) if kind != "no_flux_scale" else None,
        "extra_scatter_dex": extra,
        "line_snr": line_snr,
        "logsfr_line_meas": None if (limit or logsfr_meas is None) else logsfr_meas,
        "logsfr_line": None if (limit or logsfr_meas is None) else S.inflate(logsfr_meas, extra),
        "logsfr_line_limit": limit,
        "logsfr_line_kind": kind,
        "logsfr_sed": summary.get("logsfr"),
        "logmstar": logm,
        "main_sequence": {
            "relation": scfg.main_sequence,
            "coefficients": {k: ms[k] for k in ("a", "b", "c", "logm0", "z0")},
            "form": "log SFR = a (log M* - logm0) + b + c log10((1 + z) / (1 + z0))",
            "sigma": sigma, "imf": ms["imf"], "reference": ms["reference"],
            "imf_note": "not converted: the line SFR (Kennicutt & Evans 2012) and the bagpipes "
                        "masses assume a Kroupa IMF, ~0.03-0.04 dex above Chabrier",
            "z": cfg.z, "logmstar": logm["p50"], "logsfr_ms": logsfr_ms,
            "delta_ms": None if (limit or logsfr_meas is None) else S.inflate(S.pct(delta), extra),
            "delta_ms_limit": (limit["logsfr"] - float(np.nanmedian(ms_draws))) if limit else None,
            "delta_ms_kind": kind,
            "delta_ms_sed": delta_sed,
        },
        "n_draws": int(n),
        "sed_pairing": sed.pairing,
    }
    ctx.write_json("summary", out)
    missing = np.full(n, -1, dtype=np.int64)
    np.savez(str(ctx.product("draws")),
             av_gas=np.asarray(av, dtype=float), a_line=np.asarray(a_line, dtype=float),
             logsfr=np.asarray(logsfr, dtype=float),
             logmstar=np.asarray(logm_draws, dtype=float),
             logsfr_ms=np.asarray(ms_draws, dtype=float), delta_ms=np.asarray(delta, dtype=float),
             calib_index=np.asarray(post.get("calib_index", missing)),
             chain_index=np.asarray(post.get("chain_index", missing)),
             method=np.array(dust["method"]), recipe=np.array(line.lower()), line=np.array(line),
             extra_scatter_dex=np.float64(extra), n_draws=np.int64(n))

    ctx.log.info("recipe %s, dust %s (requested %s), A_V,gas %s", line, dust["method"],
                 dust["requested"], _fmt(dust["av_gas"]))
    ctx.log.info("log L(%s) %s -> log SFR %s (%s with %.2f dex extra scatter)", line,
                 _fmt(out["loglum_line"]), _fmt(logsfr_meas), _fmt(out["logsfr_line"]), extra)
    ctx.log.info("SED: log M* %s, log SFR %s", _fmt(logm), _fmt(out["logsfr_sed"]))
    ctx.log.info("%s at log M* = %.2f, z = %.4f: log SFR_MS = %.3f (sigma %.2f); "
                 "delta_MS line %s, SED %s", scfg.main_sequence, logm["p50"], cfg.z, logsfr_ms,
                 sigma, _fmt(out["main_sequence"]["delta_ms"]), _fmt(delta_sed))
    return {
        "line": line, "dust": dust["method"], "line_snr": line_snr, "logsfr_line_kind": kind,
        "logsfr_line_limit": limit["logsfr"] if limit else None,
        "av_gas": dust["av_gas"], "logsfr_line": out["logsfr_line"],
        "ebv_halpha_hbeta": red["ebv"] if red else None,
        "ebv_flag": red["flag"] if red else None,
        "logsfr_sed": out["logsfr_sed"], "logmstar": logm,
        "logsfr_ms": logsfr_ms, "delta_ms": out["main_sequence"]["delta_ms"],
    }


def no_balmer_line(ctx, cfg, scfg, post, lines, summary, sed, n):
    """sfr.json and sfr_draws.npz without a Balmer line: no line SFR and no dust (kind
    no_balmer_line); the SED values and the main-sequence offset of the SED SFR are kept, and the
    draws carry A_V,gas = 0 so the ism stage still runs (its ratios without a dust correction)."""
    ms = S.main_sequence_params(scfg.main_sequence)
    logm = summary["logmstar"]
    logsfr_ms, sigma = S.main_sequence(logm["p50"], cfg.z, scfg.main_sequence)
    logm_draws = sed.get("logmstar", LOGM_KEYS)
    if logm_draws is None:
        logm_draws = np.full(n, logm["p50"])
    ms_draws = S.main_sequence(logm_draws, cfg.z, scfg.main_sequence)[0]
    logsfr_sed_draws = sed.get("logsfr", LOGSFR_KEYS)
    if logsfr_sed_draws is not None and sed.pairing.get("logsfr") != "summary":
        delta_sed = S.pct(logsfr_sed_draws - ms_draws)
    else:
        delta_sed = S.shift(summary.get("logsfr"), -logsfr_ms)
    ctx.log.warning("no Balmer line among the fitted lines %s: no line SFR and no dust correction", lines)
    out = {
        "recipe": None, "line": None, "dust": {"method": "none", "requested": str(scfg.dust), "av_gas": None},
        "reddening": None, "loglum_line": None, "loglum_line_corr": None, "extra_scatter_dex": 0.0,
        "line_snr": None, "logsfr_line_meas": None, "logsfr_line": None, "logsfr_line_limit": None,
        "logsfr_line_kind": "no_balmer_line", "logsfr_sed": summary.get("logsfr"), "logmstar": logm,
        "main_sequence": {
            "relation": scfg.main_sequence, "coefficients": {k: ms[k] for k in ("a", "b", "c", "logm0", "z0")},
            "form": "log SFR = a (log M* - logm0) + b + c log10((1 + z) / (1 + z0))",
            "sigma": sigma, "imf": ms["imf"], "reference": ms["reference"], "z": cfg.z,
            "logmstar": logm["p50"], "logsfr_ms": logsfr_ms, "delta_ms": None, "delta_ms_limit": None,
            "delta_ms_kind": "no_balmer_line", "delta_ms_sed": delta_sed},
        "n_draws": int(n), "sed_pairing": sed.pairing,
    }
    ctx.write_json("summary", out)
    missing = np.full(n, -1, dtype=np.int64)
    nan = np.full(n, np.nan)
    np.savez(str(ctx.product("draws")), av_gas=np.zeros(n), a_line=np.zeros(n), logsfr=nan,
             logmstar=np.asarray(logm_draws, dtype=float), logsfr_ms=np.asarray(ms_draws, dtype=float),
             delta_ms=nan, calib_index=np.asarray(post.get("calib_index", missing)),
             chain_index=np.asarray(post.get("chain_index", missing)), method=np.array("none"),
             recipe=np.array("none"), line=np.array(""), extra_scatter_dex=np.float64(0.0), n_draws=np.int64(n))
    return {"line": None, "dust": "none", "logsfr_line_kind": "no_balmer_line", "logsfr_line": None,
            "logsfr_sed": out["logsfr_sed"], "logmstar": logm, "logsfr_ms": logsfr_ms, "delta_ms": None}


def flux_scale_measured(ctx):
    """False when sed_products marked the (slit) line flux scale as not measured."""
    p = ctx.optional("sed_products", "calib")
    if p is None:
        return True
    with np.load(str(p), allow_pickle=False) as d:
        return bool(d["scale_measured"]) if "scale_measured" in d.files else True


def _fmt(p):
    if p is None:
        return "n/a"
    return "{:.3f} (+{:.3f}/-{:.3f})".format(p["p50"], p["p84"] - p["p50"], p["p50"] - p["p16"])
