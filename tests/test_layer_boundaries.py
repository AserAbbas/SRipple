"""Layer boundaries, control types and distribution safeguards."""

from pathlib import Path

import numpy as np
import pytest

import sripple as sr
from sripple.decomposition import _response


@pytest.mark.parametrize("water", [None, 10.0])
@pytest.mark.parametrize("loss", [0.0, 0.025])
def test_subdivision_invariance(water, loss):
    def trial(n):
        p = sr.SeabedProfile.from_arrays(
            [0.05] * n,
            [200.0] * (n + 1),
            [400.0] * (n + 1),
            [1800.0] * (n + 1),
            water_depth=water,
            ds=[loss] * (n + 1),
        )
        return sr.decompose_wavefield(p, [0.05, 0.2, 20.0], [5.0, 20.0, 80.0])

    a, b = trial(0), trial(1)
    assert a.receiver_accepted.all() and b.receiver_accepted.all()
    for term in ("total", "guided", "p", "sv", "additional_poles"):
        np.testing.assert_array_equal(getattr(a, term), getattr(b, term))


@pytest.mark.parametrize("water", [None, 10.0])
def test_transparent_shear_keeps_compressional_contrasts(water):
    p = sr.SeabedProfile.from_arrays(
        [2.0, 5.0],
        [200.0] * 3,
        [550.0, 500.0, 400.0],
        [1800.0] * 3,
        ds=[0.015] * 3,
        water_depth=water,
    )
    w = 2 * np.pi * 20
    k = np.linspace(0.02, 1.9, 76)
    np.testing.assert_allclose(
        _response(p, w, k, 0.0), sr.vertical_green(p, k, w), rtol=1.0e-10, atol=1.0e-21
    )
    # The two P-speed contrasts must not disappear.
    uniform = sr.SeabedProfile((), p.halfspace, p.water)
    assert (
        np.max(abs(_response(p, w, k, 0.0) / sr.vertical_green(uniform, k, w) - 1))
        > 0.01
    )


def test_narrow_vertical_cut_agrees_with_inclined_total():
    p = sr.SeabedProfile.from_arrays(
        [5.0], [150.0, 200.0], [400.0, 400.0], [1800.0, 1800.0], ds=[0.0, 0.0]
    )
    a, b = [
        sr.decompose_wavefield(p, [20], [5.0, 20.0, 80.0], contour=c)
        for c in ("vertical", "inclined")
    ]
    assert a.receiver_accepted.all() and b.receiver_accepted.all()
    np.testing.assert_allclose(a.reconstructed, b.reconstructed, rtol=1.0e-5, atol=0)


@pytest.mark.parametrize("bad", [True, np.bool_(False), np.array([1.0]), 1 + 2j, "1"])
def test_mixed_controls_are_checked_before_coercion(bad):
    p = sr.SeabedProfile((), sr.HalfSpace(200.0, 400.0, 1800.0))
    with pytest.raises(ValueError):
        sr.RunControl(max_seconds=bad)
    with pytest.raises(ValueError):
        sr.decompose_wavefield(p, [bad, 20.0], [1.0, 5.0])
    with pytest.raises(ValueError):
        sr.decompose_wavefield(p, [20.0], [bad, 5.0])


def test_release_readme():
    base = Path(__file__).resolve().parents[1]
    text = (base / "README.md").read_text(encoding="utf8")
    assert text.count("[![DOI]") == 1
    assert text.count("[![Codecov]") == 1
    assert f"prints **SRipple {sr.__version__}**." in text
    for name in ("synthetic_simulation", "wavefield_decomposition"):
        assert (base / "examples" / f"{name}.ipynb").is_file()
