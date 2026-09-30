"""What a stage's ``run(ctx)`` receives.

A stage module ``markhor/stages/<name>.py`` defines ``run(ctx)`` and returns a JSON-able
dict summary (recorded in its manifest). It reads upstream products only through
``ctx.require(stage, key)`` and writes only to ``ctx.product(key)``, so every file it
touches is declared in markhor.layout.PRODUCTS.

Kept importable under Python 3.7.
"""

import json
import logging
import sys
from pathlib import Path

from markhor.cosmo import get_cosmology


class MissingInput(RuntimeError):
    pass


class Context(object):
    def __init__(self, cfg, settings, layout, stage):
        self.cfg = cfg
        self.settings = settings
        self.layout = layout
        self.stage = stage
        self.log = _make_logger(stage)
        self._cosmo = None
        self._catalog = None

    # ---- paths ------------------------------------------------------------
    @property
    def stage_dir(self):
        return self.layout.stage_dir(self.stage)

    def product(self, key, stage=None):
        """Path of a declared product of this stage (or of ``stage``)."""
        return self.layout.product(stage or self.stage, key)

    def require(self, stage, key):
        """Path of an upstream product that must already exist."""
        p = self.layout.product(stage, key, create_dir=False)
        if not p.exists():
            raise MissingInput(
                "{} needs {} from stage '{}' ({}). Run: python -m markhor run {} --stages {}".format(
                    self.stage, key, stage, p, self.cfg.source, stage))
        return p

    def optional(self, stage, key):
        p = self.layout.product(stage, key, create_dir=False)
        return p if p.exists() else None

    # ---- json helpers -----------------------------------------------------
    def write_json(self, key, obj):
        from markhor.manifest import _json_default
        path = self.product(key)
        with open(str(path), "w") as fh:
            json.dump(obj, fh, indent=2, sort_keys=False, default=_json_default)
        return path

    def read_json(self, stage, key):
        with open(str(self.require(stage, key))) as fh:
            return json.load(fh)

    # ---- shared resources -------------------------------------------------
    @property
    def cosmo(self):
        if self._cosmo is None:
            self._cosmo = get_cosmology(self.cfg.cosmology)
        return self._cosmo

    @property
    def catalog(self):
        """CUBS_allspec information for the target (field, QSO, A_lambda, IDs); cached."""
        if self._catalog is None:
            from markhor.catalog import target_catalog_info
            self._catalog = target_catalog_info(self.cfg, self.settings)
        return self._catalog


def _make_logger(stage):
    log = logging.getLogger("markhor." + stage)
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("[%(name)s] %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log
