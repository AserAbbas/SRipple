# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent phase, amplitude, geometry and notebook checks."""
import numpy as np
import pytest
from scipy.special import hankel1

from sripple import fdbf_power
from sripple.notebook import steps


@pytest.mark.parametrize("steering", ["plane", "cylindrical"])
@pytest.mark.parametrize("weighting", ["none", "sqrt"])
@pytest.mark.parametrize("normalize", [False, True])
def test_complex_sum(steering, weighting, normalize):
    r = np.array([1., 4., 7., 16.])
    f = np.array([2., 18.])
    v = np.array([120., 200., 320.])
    u = np.array([[1j, 2-3j, 1+1j, -1], [3, 6j, 2+3j, 7-2j]])
    original = u.copy()
    actual = fdbf_power(u, r, f, v, normalize, steering=steering, weighting=weighting)
    for i, frequency in enumerate(f):
        for j, speed in enumerate(v):
            phase = 2*np.pi*frequency*r/speed
            if steering == "cylindrical":
                phase = np.angle(hankel1(0, phase))
            a = u[i]/abs(u[i]) if normalize else u[i]
            w = np.sqrt(r) if weighting == "sqrt" else np.ones_like(r)
            expected = abs(sum(w*a*np.exp(-1j*phase)))**2
            np.testing.assert_allclose(actual[i, j], expected, rtol=1e-12)
    np.testing.assert_array_equal(u, original)


def test_point_source_near_and_far():
    r = np.arange(1., 26.)
    v = np.arange(120., 321.)
    u = hankel1(0, 2*np.pi*3*r[None, :]/200)
    p = fdbf_power(u, r, [3], v, steering="cylindrical")
    assert v[p.argmax()] == 200
    assert v[fdbf_power(u, r, [3], v).argmax()] != 200
    np.testing.assert_allclose(p.max(), len(r)**2)
    far = r + 1e5
    plane = fdbf_power(u, far, [3], v)
    cyl = fdbf_power(u, far, [3], v, steering="cylindrical")
    np.testing.assert_allclose(plane, cyl, atol=1e-5)


@pytest.mark.parametrize("options, name", [
    ({"steering": "wrong"}, "IMAGE_STEERING"),
    ({"weighting": "wrong"}, "IMAGE_WEIGHTING"),
    ({"normalize_traces": "False"}, "IMAGE_NORMALIZE_TRACES"),
])
def test_control_errors(options, name):
    with pytest.raises(ValueError, match=name):
        fdbf_power([[1, 1, 1]], [1, 2, 3], [1], [200], **options)


def test_missing_and_invalid_samples():
    opts = {"steering": "cylindrical", "weighting": "sqrt"}
    for r, f in [([0, 1, 2], 4), ([1, 2, 3], 0)]:
        with pytest.raises(ValueError, match="positive"):
            fdbf_power([[1, 1, 1]], r, [f], [200], **opts)
    p = fdbf_power([[1, np.nan, 1, 0], [1, 1, 1, np.nan]],
                   [1, 2, 3, 4], [2, 3], [200], **opts)
    assert np.isnan(p[0, 0]) and np.isfinite(p[1, 0])


@pytest.mark.parametrize("overrides", [{}, {"IMAGE_STEERING": "plane", "IMAGE_WEIGHTING": "sqrt",
                                             "IMAGE_NORMALIZE_TRACES": False}])
def test_step_six(overrides):
    from matplotlib import pyplot as plt
    r = np.arange(1., 31.)
    f = np.array([8., 10.])
    u = hankel1(0, 2*np.pi*f[:, None]*r/200.)
    group = {"offset_m": r, "spectra": u.copy(), "label": "Vertical displacement", "sensor": "uz"}
    simulation = {"groups": [group], "frequency_hz": f}
    fig, result = steps.images(True, simulation, 100., 300., 2., None, 0., **overrides)[0]
    try:
        assert result["steering"] == overrides.get("IMAGE_STEERING", "cylindrical")
        assert result["weighting"] == overrides.get("IMAGE_WEIGHTING", "none")
        assert result["normalize_traces"] == overrides.get("IMAGE_NORMALIZE_TRACES", True)
        np.testing.assert_allclose(result["receiver_weights"], np.sqrt(r) if overrides else np.ones_like(r))
        if not overrides:
            np.testing.assert_allclose(result["picks_m_s"], 200.)
        np.testing.assert_array_equal(group["spectra"], u)
    finally:
        plt.close(fig)

