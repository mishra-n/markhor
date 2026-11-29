"""The example target files in examples/ load with the current defaults."""

from pathlib import Path

import pytest

from markhor import registry
from markhor.config import MARKHOR_ROOT, load_config

EXAMPLES = sorted((Path(MARKHOR_ROOT) / "examples").glob("*.yaml"))


def test_there_are_examples():
    assert [p.name for p in EXAMPLES] == ["images_and_cube.yaml", "photometry_only.yaml", "table_and_spectrum.yaml"]


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_loads(path):
    cfg = load_config(path)
    assert cfg.name == "mygalaxy"
    expected = {"images_and_cube": ("images", "muse"), "photometry_only": ("table", "none"),
                "table_and_spectrum": ("table", "slit")}[path.stem]
    assert (registry.photometry_source(cfg), registry.spectrum_source(cfg)) == expected
    for band in cfg.bands_list:
        assert Path(band.filter_curve).is_file(), band.filter_curve
