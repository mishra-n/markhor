"""The stage DAG: order, environment, dependencies, config sections and external inputs.

Shared by the runner (fitting env) and the per-stage entry point (either env), so it is
kept importable under Python 3.7.
"""

from collections import OrderedDict

from markhor import optional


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


_ALL_STAGES = [
    Stage("astrometry", "fitting", [],
          ["target", "paths", "bands", "astrometry", "muse.cube", "muse.valid_spaxels"],
          "per-band WCS offsets relative to the reference band", ["imaging.py", "extract.py"]),
    Stage("photometry", "fitting", ["astrometry"],
          ["target", "paths", "bands", "segmap", "reddening", "cosmology",
           "photometry.apply_astrometry", "photometry.cutout_kpc", "photometry.bkg_clip_sigma",
           "photometry.bkg_seed", "photometry.qso_subtraction", "photometry.empty_apertures",
           "photometry.method", "photometry.fwdmodel", "hst_segmap"],
          "segment-summed photometry in every band, dereddened (or forward-modelled photometry, or a flux table)",
          ["imaging.py", "filters.py", "catalog.py", "groundpsf.py", "hstpsf.py", "imgfwd.py", "bandpsf.py",
           "fsf.py", "fsf_point.py"]),
    Stage("spectrum", "fitting", ["astrometry"],
          ["target", "paths", "muse", "segmap", "spectrum", "cosmology", "hst_segmap"],
          "segment-summed cube spectrum, annulus contamination subtracted (or a forward-modelled one, or a 1-D spectrum)",
          ["extract.py", "imaging.py", "fwdmodel.py", "fsf.py", "fsf_point.py", "qsosub.py", "slitspec.py"]),
    Stage("linefit", "fitting", ["spectrum"],
          ["target.z", "muse", "lines"],
          "emission-line MCMC fit, EWs", ["lines.py"]),
    Stage("phot_correct", "fitting", ["photometry", "linefit"],
          ["target.z", "bands", "photometry.emline_correction", "photometry.emline_norm",
           "photometry.peg", "phot_correct"],
          "calibration terms, emission-line correction (+ predicted lines), optional peg to a reference band",
          ["photometry.py", "peg_check.py", "filters.py", "sfr.py", "lines.py"]),
    Stage("sed_fit", "bagpipes", ["phot_correct", "spectrum", "linefit"],
          ["target", "bands", "muse", "lines.sky_lines", "lines.edge_margin",
           "lines.sigma_v_bounds", "lines.dz_bound", "bagpipes.lines_in_sed",
           "bagpipes.use_spectrum", "bagpipes.wave_range", "bagpipes.err_scale",
           "bagpipes.mask_half_width", "bagpipes.sky_half_width", "bagpipes.n_live",
           "bagpipes.seed", "bagpipes.calib", "bagpipes.fit_instructions", "bagpipes.photometry",
           "bagpipes.phot_err_floor"],
          "bagpipes fit to the photometry and the cube spectrum (+ emission lines with bagpipes.lines_in_sed)",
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
]


def _present(stages):
    """The stages whose module is part of this distribution, with dependencies on the absent ones
    removed. With every stage module present this is the list unchanged."""
    have = [s for s in stages if optional.available(s.module)]
    names = set(s.name for s in have)
    for s in have:
        s.deps = [d for d in s.deps if d in names]
    return have


STAGES = OrderedDict((s.name, s) for s in _present(_ALL_STAGES))


def get_stage(name):
    try:
        return STAGES[name]
    except KeyError:
        raise KeyError("unknown stage '{}' (stages: {})".format(name, ", ".join(STAGES)))


# Where a target's spectrum comes from (the top-level config key spectrum_source): the MUSE cube
# (muse, the default), an LDSS3/IMACS/DESI 1-D spectrum (slit; markhor.slitspec), or nowhere (none:
# photometry only, no emission lines).
SPECTRUM_SOURCES = ("muse", "slit", "none")

# Config sections a stage hashes besides Stage.config_keys when the spectrum is not MUSE's. A MUSE
# target hashes exactly Stage.config_keys, so these sections (added for the slit and photometry-only
# targets) changed no existing stage's hash.
SOURCE_KEYS = {
    "spectrum": {"slit": ["slit"]},
    "sed_products": {"slit": ["slit_calib"]},
    "calib_lines": {"slit": ["slit_calib"]},
}

# Stages that measure or use the target's own spectrum: not applicable without one.
SPECTRUM_STAGES = ("spectrum", "linefit", "calib_lines", "sfr", "ism")

# Where a target's photometry comes from (the top-level config key photometry_source): measured on
# the band images (images, the default) or read from a table of fluxes (table; markhor.phottable).
PHOTOMETRY_SOURCES = ("images", "table")
# Stages that work on the band images: not applicable to a target whose photometry is a table.
IMAGE_STAGES = ("astrometry",)
# The stages that hash photometry_source and phot_table, and only when the source is not images:
# a target with images hashes exactly what it did before these keys existed.
PHOTOMETRY_SOURCE_STAGES = ("photometry", "figure")
PHOTOMETRY_SOURCE_KEYS = ["photometry_source", "phot_table"]


def photometry_source(cfg):
    src = str(cfg.get("photometry_source") or "images")
    if src not in PHOTOMETRY_SOURCES:
        raise ValueError("photometry_source must be one of {}, not {!r}".format(PHOTOMETRY_SOURCES, src))
    return src


def spectrum_source(cfg):
    src = str(cfg.get("spectrum_source") or "muse")
    if src not in SPECTRUM_SOURCES:
        raise ValueError("spectrum_source must be one of {}, not {!r}".format(SPECTRUM_SOURCES, src))
    return src


def config_keys(name, cfg):
    """The config sections whose hash decides whether stage ``name`` of this target is fresh."""
    keys = list(get_stage(name).config_keys)
    src = spectrum_source(cfg)
    if src != "muse":
        keys += ["spectrum_source"] + SOURCE_KEYS.get(name, {}).get(src, [])
    if name in PHOTOMETRY_SOURCE_STAGES and photometry_source(cfg) != "images":
        keys += PHOTOMETRY_SOURCE_KEYS
    # muse_calib changes only the targets that leave its default
    if name == "calib_lines" and str((cfg.get("muse_calib") or {}).get("mode") or "bagpipes") != "bagpipes":
        keys += ["muse_calib"]
    return keys


def applicable(name, cfg):
    """False for a stage that has nothing to do for this target (the spectrum stages of a
    photometry-only target, the image stages of a target whose photometry is a table); the runner
    records it as n/a instead of running it."""
    return na_reason(name, cfg) is None


def na_reason(name, cfg):
    """Why stage ``name`` has nothing to do for this target, or None when it applies."""
    if spectrum_source(cfg) == "none" and name in SPECTRUM_STAGES:
        return "spectrum_source {}".format(cfg.get("spectrum_source"))
    if photometry_source(cfg) == "table" and name in IMAGE_STAGES:
        return "photometry_source {}".format(cfg.get("photometry_source"))
    return None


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
        option = "photometry.qso_subtraction.method: psf"
        FIELDS_DIR = optional.require("markhor.fieldbuild", option).FIELDS_DIR
        hst_band = optional.require("markhor.hstseg", option).hst_band
        try:
            hb = hst_band(Path(FIELDS_DIR) / "{}.yaml".format(field))
        except Exception:
            return None, None
        return root / "hst_psf" / "qso_sub.npz", hb["image"]
    return root / "ground_psf" / "{}_qso.npz".format(band.key), None


def band_psf_inputs(cfg, settings):
    """The band-PSF files the forward model reads for this target (markhor.imgfwd.measure_band): each
    ground band's band_psf/<band>.npz; its band_psf/per_target/<band>/<target>.npz where one exists
    and photometry.fwdmodel.per_target_psf is on; for a band with psf_stretch: psfsize, the field's
    hst.npz (the stretched kernels) and the band's DR10 psfsize maps."""
    bandpsf = optional.require("markhor.bandpsf", "photometry.method: fwdmodel")
    imgfwd = optional.require("markhor.imgfwd", "photometry.method: fwdmodel")
    field, target = cfg.target.field, cfg.target.name
    per_target = bool(cfg.photometry.fwdmodel.get("per_target_psf", False))
    out, stretch = [], False
    for b in cfg.bands_list:
        if b.space:
            continue
        out.append(str(bandpsf.band_path(field, settings, b.key)))
        if per_target:
            p = bandpsf.per_target_path(field, settings, b.key, target)
            if p.is_file():
                out.append(str(p))
        if imgfwd.psf_stretch_mode(b) != "off":
            stretch = True
            out += imgfwd.psfsize_files(field, settings, b)
    if stretch:
        out.append(str(bandpsf.hst_path(field, settings)))
    return out


def external_inputs(name, cfg, settings):
    """Files outside the run directory that a stage reads (for freshness checks)."""
    bands = cfg.bands_list
    images = [b.image for b in bands]
    curves = [b.filter_curve for b in bands]
    catalog = optional.maybe("markhor.catalog")              # the survey catalogues, when there are any
    catalogs = catalog.survey_catalogs(cfg.target.field, settings) if catalog else {}
    allspec = catalogs.get("allspec")
    if name == "astrometry":
        if cfg.astrometry.source == "field":
            out = [field_offsets_path(cfg.target.field, settings)]
        else:
            out = images + ([cfg.muse.cube] if cfg.astrometry.include_muse and cfg.muse.cube else [])
    elif name == "photometry" and photometry_source(cfg) == "table":
        out = [cfg.phot_table.file]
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
            out += band_psf_inputs(cfg, settings)
            out = [p for p in out if p and (not str(p).startswith(root) or os.path.isfile(p))]
    elif name == "spectrum" and spectrum_source(cfg) == "slit":
        aux = cfg.slit.get("aux_file")
        out = [cfg.slit.file] + ([str(aux).partition("::")[0]] if aux else [])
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
    elif name == "sed_products" and spectrum_source(cfg) == "slit":
        # the slit line scale reads the spectrum (not a dependency of sed_products for MUSE targets)
        out = [_run_product(cfg, settings, "spectrum", "spectrum")]
    elif name == "sed_fit":
        out = [cfg.band(k).filter_curve for k in cfg.sed_band_keys]
    elif name == "environment":
        out = [allspec, catalogs.get("masses")]
    elif name == "figure":
        out = images + curves
    else:
        out = []
    return [p for p in out if p]


def _run_product(cfg, settings, stage, key):
    import os
    from markhor.layout import PRODUCTS
    return os.path.join(str(settings.output_root), str(cfg.name), stage, PRODUCTS[stage][key])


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
