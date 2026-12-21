# SPDX-License-Identifier: GPL-3.0-or-later
"""Common profile display and failed-export recovery in the user notebooks."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sripple.notebook import helpers, steps, wavefield


def test_same_water_column_and_values_in_both_examples(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    halfspace = {"vs": 200, "vp": 400, "density": 1800, "ds": .0125, "dp": .0125}
    profile, figure = steps.simulation_profile(
        [], halfspace, 10., 1500., 1000., "per_material", .02, "kjartansson",
        20., None, 30., True,
    )
    other = wavefield.property_panels(profile, 30., True)
    try:
        assert len(figure.axes) == len(other.axes) == 5
        for left, right in zip(figure.axes, other.axes):
            assert left.get_ylim() == right.get_ylim() == (30., -10.)
            assert [t.get_text() for t in left.texts] == [t.get_text() for t in right.texts]
        assert "1500" in [t.get_text() for t in figure.axes[1].texts]
        np.testing.assert_allclose(figure.axes[2].lines[0].get_xdata(), 1.25)
        assert "20 Hz" in figure._suptitle.get_text()
        with pytest.raises(ValueError, match="PROFILE_MAX_DEPTH_M"):
            helpers.plot_profile_panels(profile, max_depth=True)
    finally:
        plt.close(figure)
        plt.close(other)


def test_simulation_export_requires_settings_before_success(monkeypatch, tmp_path):
    notices = []
    monkeypatch.setattr(steps.sim, "export_simulation", lambda *a, **kw: {})
    monkeypatch.setattr(helpers, "save_figure", lambda *args: None)
    monkeypatch.setattr(helpers, "notice", lambda text, kind: notices.append(kind))

    def fail(folder):
        assert (folder / "INCOMPLETE.txt").is_file()
        raise OSError("disk full")

    args = ({}, [], None, None, None, None, [], [], None, None, None, [])
    with pytest.raises(OSError, match="disk full"):
        steps.save_simulation(*args, output_parent=tmp_path, save_settings=fail)
    failed = next(tmp_path.iterdir())
    assert (failed / "INCOMPLETE.txt").is_file() and not notices

    def record(folder):
        (folder / "notebook_settings.json").write_text("{}", encoding="utf8")

    good, _ = steps.save_simulation(*args, output_parent=tmp_path, save_settings=record)
    assert good != failed and notices == ["success"]
    assert (good / "notebook_settings.json").is_file()
    assert not (good / "INCOMPLETE.txt").exists()
    assert (failed / "INCOMPLETE.txt").is_file()


def test_copied_notebook_guide_references():
    examples = Path(__file__).resolve().parents[1] / "examples"
    for name in ["synthetic_simulation", "wavefield_decomposition"]:
        cells = json.loads((examples / f"{name}.ipynb").read_text("utf8"))["cells"]
        markdown = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
        assert "METHODS.md" in markdown
        assert "](../" not in markdown
