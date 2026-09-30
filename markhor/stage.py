"""Run one stage in the current interpreter: ``python -m markhor.stage <stage> <target.yaml>``.

The runner launches this with the interpreter of the stage's environment. It builds the
Context, calls ``markhor.stages.<stage>.run(ctx)``, and writes the stage manifest whether
the stage succeeds or fails. Kept importable under Python 3.7.
"""

import importlib
import sys
import time
import traceback
from pathlib import Path

from markhor.config import MARKHOR_ROOT, load_config, load_settings
from markhor.context import Context
from markhor.layout import Layout, PRODUCTS
from markhor.manifest import code_hash, fingerprint, now, write_manifest
from markhor.registry import external_inputs, get_stage, upstream_products


def stage_code_files(stage_name):
    """Source files whose hash is recorded in the stage manifest."""
    pkg = MARKHOR_ROOT / "markhor"
    files = [pkg / "stages" / (stage_name + ".py")]
    if (pkg / (stage_name + ".py")).is_file():
        files.append(pkg / (stage_name + ".py"))
    if (pkg / stage_name).is_dir():
        files += sorted((pkg / stage_name).glob("*.py"))
    for pattern in get_stage(stage_name).code:
        files += sorted(pkg.glob(pattern))
    seen, out = set(), []
    for f in files:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def stage_inputs(stage_name, cfg, settings, layout):
    return ([str(p) for p in external_inputs(stage_name, cfg, settings)]
            + [str(p) for p in upstream_products(stage_name, layout)])


def manifest_record(stage_name, cfg, settings, layout):
    """The manifest fields known before the stage runs.

    ``includes`` fingerprints the files the target config includes, for provenance. They
    do not decide freshness: ``config_hash`` covers what they contribute to the merged
    config, so a change there that matters to the stage already makes it stale.
    """
    spec = get_stage(stage_name)
    raw = cfg.raw
    return {
        "stage": stage_name,
        "target": cfg.name,
        "config_file": cfg.source,
        "includes": [fingerprint(p) for p in cfg.includes],
        "config_hash": cfg.section_hash(spec.config_keys),
        "config": {k: _dotted(raw, k) for k in spec.config_keys},
        "inputs": [fingerprint(p) for p in stage_inputs(stage_name, cfg, settings, layout)],
        "code_hash": code_hash(stage_code_files(stage_name)),
        "python": sys.executable,
        "started": now(),
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: python -m markhor.stage <stage> <target.yaml>", file=sys.stderr)
        return 2
    stage_name, target = argv
    spec = get_stage(stage_name)
    settings = load_settings()
    settings.apply_to_current_process()
    cfg = load_config(target)
    layout = Layout(cfg, settings)
    ctx = Context(cfg, settings, layout, stage_name)

    record = manifest_record(stage_name, cfg, settings, layout)
    t0 = time.time()
    status = 1
    try:
        module = importlib.import_module(spec.module)
        summary = module.run(ctx) or {}
        record["status"] = "ok"
        record["summary"] = summary
        status = 0
    except Exception as exc:  # recorded, then re-raised as a non-zero exit
        record["status"] = "failed"
        record["error"] = "{}: {}".format(type(exc).__name__, exc)
        record["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        record["finished"] = now()
        record["seconds"] = round(time.time() - t0, 1)
        record["outputs"] = [
            str(layout.product(stage_name, k))
            for k in sorted(PRODUCTS[stage_name])
            if layout.product(stage_name, k).exists()
        ]
        write_manifest(layout.manifest(stage_name), record)
    return status


def _dotted(data, dotted):
    node = data
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


if __name__ == "__main__":
    sys.exit(main())
