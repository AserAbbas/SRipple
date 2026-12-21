"""Shared controls for the two public notebooks and the decomposition limits."""
import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sripple.notebook import helpers, steps, wavefield


def _profile_cell(name):
    path = Path(__file__).resolve().parents[1] / "examples" / (name + ".ipynb")
    cells = json.loads(path.read_text("utf-8"))["cells"]
    return next("".join(c["source"]) for c in cells
                if "".join(c["source"]).startswith("# USER PROFILE INPUTS"))


def test_shared_controls_and_units():
    def inputs(name):
        return {n.targets[0].id: n.value for n in ast.parse(_profile_cell(name)).body
                if isinstance(n, ast.Assign)}

    controls = inputs("wavefield_decomposition")
    assert set(controls) == set(inputs("synthetic_simulation"))
    assert not {"CUSTOM", "PAPER", "LAYERED", "SOIL"}.intersection(controls)
    assert ast.literal_eval(controls["LAYERS"]) == []
    half = {k.arg: ast.literal_eval(k.value) for k in controls["HALFSPACE"].keywords}
    assert half["dp"] == half["ds"] == 0.0125
    assert ast.literal_eval(controls["WATER_DEPTH_M"]) is None


@pytest.fixture
def profile():
    return helpers.make_profile(
        [dict(thickness=3., vs=150., vp=350., density=1750., dp=.01, ds=.02)],
        dict(vs=200., vp=400., density=1800., dp=.0125, ds=.0125), water_depth_m=10.
    )


def test_decomposition_uses_distance_from_source(profile):
    group = dict(type="vertical_displacement", depth_m=0., x_m=[-4., 6., 0., 8.])
    radii, fig = steps.decomposition_geometry(profile, [group], 2., "vertical", 0.)
    try:
        np.testing.assert_array_equal(radii, [2., 4., 6.])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("direction,depth,receiver,z", [
    ("vertical", 1., "vertical_displacement", 0.),
    ("radial", 0., "vertical_displacement", 0.),
    ("vertical", 0., "pressure", 0.),
    ("vertical", 0., "vertical_displacement", [0., 1.]),
])
def test_decomposition_refuses_unsupported_survey(profile, direction, depth, receiver, z):
    groups = [dict(type=receiver, depth_m=z, x_m=[5., 10.])]
    with pytest.raises(ValueError, match="Synthetic Simulation"):
        steps.decomposition_geometry(profile, groups, 0., direction, depth)


def test_elastic_contour_requires_elastic_profile(profile):
    with pytest.raises(ValueError, match="DAMPING_MODE"):
        wavefield.decompose([10.], profile, [3.], "elastic", progress=None)

