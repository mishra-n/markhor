"""Output layout: <output_root>/<target>/<stage>/<product>.

Every file a stage writes is declared here, so producers and consumers agree on names
and nothing is ever written outside the target's run directory. Paths inside the
read-only roots of settings.yaml (the CUBS_dwarfs data and reference products) are
refused.

Kept importable under Python 3.7.
"""

from pathlib import Path

# stage -> {product key: filename}. `{name}` expands to the target name.
PRODUCTS = {
    "astrometry": {
        "offsets": "offsets.json",
        "sources": "sources.csv",
        "plot": "offsets.pdf",
    },
    "photometry": {
        "table": "phot_raw.csv",
        "plot": "phot_diagnostic.pdf",
        "fwd_plot": "phot_fwdmodel.pdf",
    },
    "spectrum": {
        "spectrum": "spectrum_1d.fits",
        "noise": "noise.npz",
        "plot": "contamination.pdf",
        "masks_plot": "contamination_masks.pdf",
        "qso_model": "qso_model.npz",
        "qso_plot": "qsosub.pdf",
        "slit_plot": "slit_spectrum.pdf",         # spectrum_source slit (markhor.slitspec)
    },
    "linefit": {
        "chain": "chain.npz",
        "ews": "ews.csv",
        "summary": "linefit_summary.json",
        "plot": "linefit.pdf",
        "corner": "corner.pdf",
    },
    "phot_correct": {
        "table": "phot_bagpipes.csv",
        "peg_check": "peg_check.json",
    },
    "sed_fit": {
        "settings": "fit_settings.json",
        "pipes": "pipes",                      # bagpipes working tree (posterior/, plots/, ...)
        "posterior": "pipes/posterior/{name}.h5",
        "plot_fit": "sed_fit.pdf",
    },
    "sed_products": {
        "summary": "sed_summary.json",
        "panel": "sed_panel.npz",
        "calib": "calib_samples.npz",
        "posteriors": "sed_posteriors.npz",
        "absorption": "stellar_absorption.npz",
        "lines": "sed_lines.npz",
        "slit_calib_plot": "slit_calib.pdf",      # spectrum_source slit (markhor.sed.slitcal)
    },
    "calib_lines": {
        "table": "line_fluxes.csv",
        "posteriors": "line_posteriors.npz",
    },
    "sfr": {
        "summary": "sfr.json",
        "draws": "sfr_draws.npz",
    },
    "ism": {
        "summary": "ism.json",
        "draws": "ism_draws.npz",
        "plot": "ism_diagnostics.pdf",
    },
    "environment": {
        "data": "environment.npz",
        "plot": "environment.pdf",
    },
    "figure": {
        "summary": "{name}_summary.pdf",
    },
}

# (stage, product key) pairs that are plots: diagnostic PDFs that no stage reads. They are
# left out of the downstream stages' inputs (registry.upstream_products), so redrawing a
# plot does not make everything after it stale. Any PDF product counts, so a new one does
# too.
PLOT_KEYS = frozenset(
    (stage, key)
    for stage, products in PRODUCTS.items()
    for key, filename in products.items()
    if key in ("plot", "masks_plot", "corner", "plot_fit") or filename.endswith(".pdf")
)

MANIFEST_NAME = "manifest.json"
LOG_NAME = "stage.log"


class LayoutError(RuntimeError):
    pass


def guard_write(path, settings):
    """Resolve ``path`` and raise unless it lies outside every read-only root."""
    from pathlib import Path as _Path
    path = _Path(path).resolve()
    for ro in settings.read_only_roots:
        if path == ro or ro in path.parents:
            raise LayoutError(
                "refusing to write to {} -- it is inside the read-only root {} "
                "(settings.yaml: read_only_roots)".format(path, ro))
    return path


class Layout(object):
    def __init__(self, cfg, settings):
        self.name = cfg.name
        self.root = settings.output_root / self.name
        self.read_only_roots = settings.read_only_roots
        self._guard(self.root)

    def _guard(self, path):
        return guard_write(path, self)

    def stage_dir(self, stage, create=True):
        if stage not in PRODUCTS:
            raise LayoutError("unknown stage '{}'".format(stage))
        d = self._guard(self.root / stage)
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def product(self, stage, key, create_dir=True):
        try:
            filename = PRODUCTS[stage][key]
        except KeyError:
            raise LayoutError("stage '{}' declares no product '{}' (has {})".format(
                stage, key, sorted(PRODUCTS.get(stage, {}))))
        return self.stage_dir(stage, create=create_dir) / filename.format(name=self.name)

    def manifest(self, stage, create_dir=True):
        return self.stage_dir(stage, create=create_dir) / MANIFEST_NAME

    def log(self, stage):
        return self.stage_dir(stage) / LOG_NAME

    def check_writable(self, path):
        """Raise unless ``path`` is inside this target's run directory."""
        path = self._guard(path)
        if self.root.resolve() not in path.parents and path != self.root.resolve():
            raise LayoutError("{} is outside the run directory {}".format(path, self.root))
        return path
