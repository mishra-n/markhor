"""The stage DAG: order, environment, dependencies, config sections and external inputs.

Shared by the runner (fitting env) and the per-stage entry point (either env), so it is
kept importable under Python 3.7.
"""

from collections import OrderedDict


class Stage(object):
    def __init__(self, name, env, deps, config_keys, summary, code=()):
        self.name = name
        self.env = env
        self.deps = list(deps)
        self.config_keys = list(config_keys)
        self.summary = summary
        # Modules (globs relative to markhor/) whose source is hashed into the manifest,
        # besides stages/<name>.py, <name>.py and <name>/.
        self.code = list(code)

    @property
    def module(self):
        return "markhor.stages." + self.name


STAGES = OrderedDict((s.name, s) for s in [
    Stage("astrometry", "fitting", [],
          ["target", "paths", "bands", "astrometry", "muse.cube", "muse.valid_spaxels"],
          "per-band WCS offsets relative to the reference band", ["imaging.py", "extract.py"]),
    Stage("photometry", "fitting", ["astrometry"],
          ["target", "paths", "bands", "segmap", "reddening", "cosmology",
           "photometry.apply_astrometry", "photometry.cutout_kpc", "photometry.bkg_clip_sigma",
           "photometry.bkg_seed", "photometry.qso_subtraction", "photometry.empty_apertures",
           "photometry.method", "photometry.fwdmodel", "hst_segmap"],
          "SExtractor-segment or forward-modelled (HST templates) photometry in every band, dereddened",
          ["imaging.py", "filters.py", "catalog.py", "groundpsf.py", "hstpsf.py", "imgfwd.py", "bandpsf.py",
           "fsf.py"]),
    Stage("spectrum", "fitting", ["astrometry"],
          ["target", "paths", "muse", "segmap", "spectrum", "cosmology", "hst_segmap"],
          "segment-summed MUSE spectrum, annulus contamination subtracted (or the HST forward model)",
          ["extract.py", "imaging.py", "fwdmodel.py", "fsf.py", "qsosub.py"]),
    Stage("linefit", "fitting", ["spectrum"],
          ["target.z", "muse", "lines"],
          "emission-line MCMC fit, EWs", ["lines.py"]),
    Stage("phot_correct", "fitting", ["photometry", "linefit"],
          ["target.z", "bands", "photometry.emline_correction", "photometry.emline_norm",
           "photometry.peg"],
          "emission-line correction, template peg check, F814W peg",
          ["photometry.py", "peg_check.py", "filters.py"]),
    Stage("sed_fit", "bagpipes", ["phot_correct", "spectrum", "linefit"],
          ["target", "bands", "muse", "lines.sky_lines", "lines.edge_margin",
           "lines.sigma_v_bounds", "lines.dz_bound", "bagpipes.lines_in_sed",
           "bagpipes.use_spectrum", "bagpipes.wave_range", "bagpipes.err_scale",
           "bagpipes.mask_half_width", "bagpipes.sky_half_width", "bagpipes.n_live",
           "bagpipes.seed", "bagpipes.calib", "bagpipes.fit_instructions", "bagpipes.photometry",
           "bagpipes.phot_err_floor"],
          "bagpipes fit to photometry + MUSE spectrum (+ emission lines with bagpipes.lines_in_sed)",
          ["sed/*.py", "lines.py", "filters.py"]),
    Stage("sed_products", "bagpipes", ["sed_fit", "linefit"],
          ["cosmology", "bagpipes.sfr_timescale_myr", "bagpipes.bin_width", "bagpipes.n_posterior",
           "muse.notch"],
          "posterior summaries, SED panel arrays, calibration samples, stellar absorption under the lines",
          ["sed/*.py", "linefit/model.py", "lines.py"]),
    Stage("calib_lines", "fitting", ["linefit", "sed_products"],
          ["target.z", "cosmology", "calib_lines", "muse.wave_medium"],
          "emission lines x spectrophotometric calibration posterior", ["sed/calib.py", "lines.py"]),
    Stage("sfr", "fitting", ["calib_lines", "sed_products"],
          ["target.z", "sfr", "calib_lines", "bagpipes.fit_instructions"],
          "line SFR (auto recipe + dust) and main-sequence offset", ["sfr.py", "lines.py"]),
    Stage("ism", "fitting", ["calib_lines", "sfr", "sed_products"],
          ["target.z", "ism", "muse.wave_medium"],
          "gas-phase metallicity and ionization class from the calibrated lines",
          ["ism.py", "sfr.py", "lines.py", "stages/sfr.py", "linefit/model.py"]),
    Stage("environment", "fitting", ["sed_products"],
          ["target", "environment", "cosmology"],
          "neighbours within dv and radius, masses, virial radii", ["catalog.py"]),
    Stage("figure", "fitting",
          ["astrometry", "spectrum", "linefit", "sed_products", "sfr", "ism", "environment"],
          ["target", "bands", "figure", "cosmology", "astrometry.reference", "muse.wave_medium",
           "environment.panel_half_width_kpc", "environment.colorbar_dv_kms"],
          "the combined summary figure", ["plots/*.py", "imaging.py", "sfr.py", "environment.py",
                                          "linefit/*.py"]),
])


def get_stage(name):
    try:
        return STAGES[name]
    except KeyError:
        raise KeyError("unknown stage '{}' (stages: {})".format(name, ", ".join(STAGES)))


def upstream_closure(names):
    """``names`` plus every stage they depend on, in DAG order."""
    need = set()
    stack = list(names)
    while stack:
        n = stack.pop()
        if n in need:
            continue
        need.add(n)
        stack.extend(get_stage(n).deps)
    return [n for n in STAGES if n in need]


def downstream_closure(names):
    out = set(names)
    changed = True
    while changed:
        changed = False
        for s in STAGES.values():
            if s.name not in out and any(d in out for d in s.deps):
                out.add(s.name)
                changed = True
    return [n for n in STAGES if n in out]


FIELD_RUN_PREFIX = "_field_"


def field_run_name(field):
    """Target name of a field-level run (<output_root>/_field_<FIELD>/)."""
    return FIELD_RUN_PREFIX + str(field)


def field_offsets_path(field, settings):
    import os
    return os.path.join(str(settings.output_root), field_run_name(field), "astrometry", "offsets.json")


def qso_model_path(field, settings, band):
    """(path, image) of the quasar PSF model for ``band`` (photometry.qso_subtraction: psf):
    markhor.hstpsf's for the field's HST image, markhor.groundpsf's for a ground band; ``image``
    is the band image the model was fitted on (None when not checkable)."""
    from pathlib import Path
    root = Path(str(settings.output_root)) / field_run_name(field)
    if band.space:
        from markhor.fieldbuild import FIELDS_DIR
        from markhor.hstseg import hst_band
        try:
            hb = hst_band(Path(FIELDS_DIR) / "{}.yaml".format(field))
        except Exception:
            return None, None
        return root / "hst_psf" / "qso_sub.npz", hb["image"]
    return root / "ground_psf" / "{}_qso.npz".format(band.key), None


def external_inputs(name, cfg, settings):
    """Files outside the run directory that a stage reads (for freshness checks)."""
    bands = cfg.bands_list
    images = [b.image for b in bands]
    curves = [b.filter_curve for b in bands]
    catalogs = settings.get("catalogs") or {}
    allspec = catalogs.get("allspec")
    if name == "astrometry":
        if cfg.astrometry.source == "field":
            out = [field_offsets_path(cfg.target.field, settings)]
        else:
            out = images + ([cfg.muse.cube] if cfg.astrometry.include_muse else [])
    elif name == "photometry":
        out = images + [cfg.segmap.file] + ([allspec] if cfg.reddening.source == "catalog" else [])
        qs = cfg.photometry.get("qso_subtraction")
        if qs is not None and str(qs.method) == "psf":
            for b in bands:
                path = qso_model_path(cfg.target.field, settings, b)[0]
                if path is not None and path.is_file():
                    out.append(str(path))
        if str(cfg.photometry.get("method", "segment")) != "segment" and cfg.hst_segmap.seg_ids:
            import os
            root = os.path.join(str(settings.output_root), field_run_name(cfg.target.field))
            out += [cfg.hst_segmap.file, os.path.join(root, "hst_psf", "qso_sub.fits")]
            out += [os.path.join(root, "band_psf", "{}.npz".format(b.key)) for b in bands if not b.space]
            out = [p for p in out if p and (not str(p).startswith(root) or os.path.isfile(p))]
    elif name == "spectrum":
        out = [cfg.muse.cube, cfg.segmap.file]
        qs = cfg.spectrum.get("qso_subtraction")
        if qs is not None and str(qs.method) == "nmf":
            import os
            out.append(os.path.join(str(settings.output_root), field_run_name(cfg.target.field), "qsosub",
                                    "qso_basis.npz"))
        if cfg.spectrum.extraction == "fwdmodel":
            import os
            fsf = os.path.join(str(settings.output_root), field_run_name(cfg.target.field), "fsf", "fsf.json")
            out += [cfg.hst_segmap.file, fsf] + [b.image for b in bands if b.key == "F814W_HST"]
            sub = os.path.join(str(settings.output_root), field_run_name(cfg.target.field), "hst_psf", "qso_sub.fits")
            if os.path.isfile(sub):
                out.append(sub)
    elif name == "phot_correct":
        out = curves
    elif name == "sed_fit":
        out = [cfg.band(k).filter_curve for k in cfg.sed_band_keys]
    elif name == "environment":
        out = [allspec, catalogs.get("masses")]
    elif name == "figure":
        out = images + curves
    else:
        out = []
    return [p for p in out if p]


def upstream_products(name, layout):
    """Existing product files of the stage's dependencies (directories and plots excluded).

    Plots (layout.PLOT_KEYS) are not inputs, so redrawing one does not rerun downstream
    stages. Manifests written before this listed them; manifest.freshness only checks the
    current inputs, so those old entries are ignored rather than read as changed.
    """
    from markhor.layout import PLOT_KEYS, PRODUCTS
    out = []
    for dep in get_stage(name).deps:
        for key in sorted(PRODUCTS[dep]):
            if (dep, key) in PLOT_KEYS:
                continue
            p = layout.product(dep, key, create_dir=False)
            if p.is_file():
                out.append(p)
    return out
