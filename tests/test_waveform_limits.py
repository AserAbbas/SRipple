"""Cross-checks for collapsed P–SV columns and surface solver selection."""

import numpy as np
import pytest
from scipy.linalg import expm, schur

import sripple as sr
from _state_space_reference import _state


def _boundary(profile, k, w):
    """Independent first-order state calculation using a stable subspace."""
    h = profile.halfspace
    # Static traction scale keeps both blocks comparable as frequency falls.
    scale = h.density*h.vs**2*k
    _, vectors, count = schur(_state(h, k, w, scale, 0.), output="complex", sort="lhp")
    assert count == 2
    stack = vectors[:, :2]
    for layer in reversed(profile.layers):
        stack = expm(-_state(layer, k, w, scale, 0.)*layer.thickness) @ stack
        stack = np.linalg.qr(stack)[0]
    return scale*np.linalg.solve(stack[:2].T, stack[2:].T).T


@pytest.mark.parametrize("frequency", [.001, .01, .125, .5, 2., 10.])
def test_thin_layer_against_state_equations(frequency):
    profile = sr.SeabedProfile(
        (sr.Layer(.1, 200., 500., 1800., .02, .02),),
        sr.HalfSpace(400., 1000., 1900., .02, .02),
    )
    k = np.array([.1, 1., 5., 10., 20.])
    w = 2*np.pi*frequency
    actual = sr.seabed_impedance(profile, k, w)
    reference = np.array([_boundary(profile, x, w) for x in k])
    np.testing.assert_allclose(actual, reference, rtol=2e-8)
    signs = np.array([1., -1.])
    mirrored = sr.seabed_impedance(profile, -k, w)
    np.testing.assert_allclose(mirrored, actual*signs[:, None]*signs, rtol=2e-8)


@pytest.mark.parametrize("direction,parts", [
    ("vertical", ("uz", "ux", "exx")),
    ("radial", ("uz", "ux", "exx")),
    ("transverse", ("ut",)),
])
@pytest.mark.parametrize("loss", [0., .02])
def test_fictitious_interfaces_at_short_range(direction, parts, loss):
    material = (250., 800., 1800., loss, loss)
    half = sr.HalfSpace(*material)
    layer = sr.Layer(.5, *material)

    def run(layers):
        profile = sr.SeabedProfile(layers, half)
        return sr.synthetic_sensor_records(
            profile, [.01], [.05, .5, 2., 20.], components=parts,
            source_direction=direction, source_depth_m=1., receiver_depth_m=1., rtol=1e-5,
        )

    plain, split = run(()), run((layer,)*4)
    for key, value in plain.items():
        assert np.max(abs(split[key]-value)) < 1e-6*np.max(abs(value))


@pytest.mark.parametrize("direction", ["vertical", "radial"])
def test_low_frequency_close_seabed_receivers(direction):
    profile = sr.SeabedProfile(
        (sr.Layer(2.5, 150., 550., 1700., .02, .02),),
        sr.HalfSpace(250., 800., 1800., .02, .02), sr.Water(12.),
    )
    args = dict(components=("ux", "uz", "exx", "p"), source_direction=direction)
    offsets = [.05, .5, 2., 20.]
    data, checks = sr.synthetic_sensor_records(
        profile, [.5], offsets, rtol=1e-5, return_info=True, **args
    )
    assert checks[0]["n_k"] <= 2_000_000
    tighter = sr.synthetic_sensor_records(
        profile, [.5], offsets, rtol=1e-7, integration="contour", **args
    )
    for key in data:
        np.testing.assert_allclose(data[key], tighter[key], rtol=1e-5)


def test_kelvin_warning_is_independent_of_sensor_count():
    profile = sr.SeabedProfile.from_arrays(
        [], [200.], [500.], [1800.], dp=[.04], ds=[.04],
        damping_model="kelvin_voigt", reference_frequency_hz=1.,
    )
    values = []
    for components in ["uz", ("uz", "ux")]:
        with pytest.warns(RuntimeWarning, match="Kelvin-Voigt extrapolation"):
            data = sr.synthetic_sensor_records(
                profile, [15.], [2., 4.], components=components, rtol=1e-6,
            )
        values.append(data["uz"])
    np.testing.assert_allclose(*values, rtol=4e-6)


def test_small_positive_loss_is_not_set_to_zero():
    profile = sr.SeabedProfile((), sr.HalfSpace(200., 500., 1800.))
    args = (profile, [10.], [2., 20.])
    low, checks = sr.synthetic_sensor_records(
        *args, damping=1e-6, components="uz", return_info=True, rtol=1e-6,
    )
    assert "deformed" in checks[0]["method"]
    reference = sr.synthetic_vertical_records(*args, damping=1e-6, rtol=1e-6)
    np.testing.assert_allclose(low["uz"], reference, rtol=1e-8)
    elastic = sr.synthetic_vertical_records(*args, damping=0., rtol=1e-6)
    assert 1e-7 < np.max(abs(low["uz"]/elastic-1)) < 1e-4

