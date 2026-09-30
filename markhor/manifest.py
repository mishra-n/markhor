"""Per-stage provenance manifests and freshness checks.

Each stage writes <stage>/manifest.json recording the config sections it depends on (as a
hash and a copy), fingerprints of every input file, the outputs, the markhor code hash of
the stage, timing, and whatever summary the stage returned. A stage is *fresh* when its
last run succeeded, its config hash and input fingerprints are unchanged, and its declared
outputs exist.

Kept importable under Python 3.7.
"""

import datetime
import hashlib
import json
import os
import socket
from pathlib import Path

# Files larger than this are fingerprinted by size + mtime instead of content (the MUSE
# cube is several GB).
HASH_LIMIT_BYTES = 200 * 1024 * 1024


def fingerprint(path):
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "exists": False}
    st = path.stat()
    fp = {"path": str(path), "exists": True, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    if path.is_file() and st.st_size <= HASH_LIMIT_BYTES:
        h = hashlib.sha1()
        with open(str(path), "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        fp["sha1"] = h.hexdigest()
    return fp


def same_fingerprint(a, b):
    if not a.get("exists") or not b.get("exists"):
        return False
    if "sha1" in a and "sha1" in b:
        return a["sha1"] == b["sha1"]
    return a.get("size") == b.get("size") and a.get("mtime_ns") == b.get("mtime_ns")


def code_hash(paths):
    h = hashlib.sha1()
    for p in sorted(str(p) for p in paths):
        try:
            with open(p, "rb") as fh:
                h.update(fh.read())
        except (IOError, OSError):
            h.update(b"missing:" + p.encode())
    return h.hexdigest()


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def write_manifest(path, record):
    record = dict(record)
    record.setdefault("host", socket.gethostname())
    tmp = Path(str(path) + ".tmp{}".format(os.getpid()))
    with open(str(tmp), "w") as fh:
        json.dump(record, fh, indent=2, sort_keys=True, default=_json_default)
    os.replace(str(tmp), str(path))


def read_manifest(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(str(path)) as fh:
        return json.load(fh)


def _json_default(obj):
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def freshness(manifest, config_hash, inputs):
    """Return (fresh: bool, reason: str) for a stage given its current inputs."""
    if manifest is None:
        return False, "never run"
    if manifest.get("status") != "ok":
        return False, "last run {}".format(manifest.get("status"))
    if manifest.get("config_hash") != config_hash:
        return False, "config changed"
    old = {fp["path"]: fp for fp in manifest.get("inputs", [])}
    for path in inputs:
        cur = fingerprint(path)
        prev = old.get(str(path))
        if prev is None:
            return False, "new input {}".format(Path(path).name)
        if not same_fingerprint(prev, cur):
            return False, "input changed: {}".format(Path(path).name)
    for out in manifest.get("outputs", []):
        if not Path(out).exists():
            return False, "output missing: {}".format(Path(out).name)
    return True, "fresh"
