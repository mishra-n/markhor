import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    # external packages the settings file names (settings.yaml `pyobs`), where there is one
    from markhor.config import load_settings
    load_settings().apply_to_current_process()
except Exception:
    pass
os.environ.setdefault("MPLBACKEND", "Agg")

# Import the compiled stack before anything pulls in pandas: pandas first can load the
# system libstdc++ (older than the conda env's) and break later matplotlib imports.
import matplotlib  # noqa: E402,F401
import scipy.integrate  # noqa: E402,F401
