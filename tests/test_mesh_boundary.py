"""Boundary rounding in graded P-SV meshes and its effect on trapped modes."""

import math

import numpy as np
import pytest
from _state_space_reference import continuum_root, modal_amplitudes

import sripple as sr
from sripple import tlm


# Supply the first step directly so the rounding case is independent of exp().
_FIRST = 3.0064880179670124
_DEPTH = 7.2
_LAST = _DEPTH - _FIRST


@pytest.mark.parametrize("water, speed", [(False, 195.0), (True, 1500.0)])
def test_terminal_step_finishes_segment(water, speed):
    assert _FIRST + _LAST == np.nextafter(_DEPTH, 0.0)
    sizes, segments = tlm._element_sizes(
        [(_DEPTH, speed)], 18.0, sr.MeshOptions(), _FIRST, 1.25, water=water
    )
    np.testing.assert_array_equal(sizes, [_FIRST, _LAST])
    np.testing.assert_array_equal(segments, [0, 0])


def test_grading_and_size_limit_across_an_interface():
    layers = [(_DEPTH, 195.0), (10.5, 540.0)]
    growth = 1.25
    next_step = _FIRST * growth * growth
    opts = sr.MeshOptions(order=5, max_dof=20)
    sizes, segments = tlm._element_sizes(layers, 18.0, opts, _FIRST, growth)
    np.testing.assert_array_equal(segments, [0, 0, 1, 1])
    np.testing.assert_array_equal(sizes, [_FIRST, _LAST, next_step, 10.5 - next_step])
    with pytest.raises(tlm.MeshLimitError, match="19 unknowns"):
        tlm._element_sizes(layers, 18.0, sr.MeshOptions(order=5, max_dof=19), _FIRST, growth)


def test_reject_one_ulp_remainder_inside_a_segment():
    # At the subnormal limit the next step cannot grow beyond a single ulp.
    step = math.ulp(0.0)
    with pytest.raises(ValueError, match="Roundoff-sized mesh remainder in segment 0"):
        tlm._element_sizes([(2 * step, 200.0)], 10.0, sr.MeshOptions(), step, 1.2)


@pytest.mark.parametrize("thickness", [1e-4, np.spacing(_DEPTH)])
def test_preserve_explicit_thin_layer(thickness):
    # Even the length of the spurious remainder can be a separate input layer.
    sizes, segments = tlm._element_sizes(
        [(1.0, 195.0), (thickness, 220.0), (2.0, 250.0)],
        18.0, sr.MeshOptions(), _FIRST, 1.25,
    )
    np.testing.assert_array_equal(sizes, [1.0, thickness, 2.0])
    np.testing.assert_array_equal(segments, [0, 1, 2])


def _profile(water=None):
    return sr.SeabedProfile(
        (sr.Layer(_DEPTH, 195, 429, 1810, 0.022, 0.022),),
        sr.HalfSpace(366, 825, 1990, 0.014, 0.014),
        water, "kjartansson", 20.0,
    )


@pytest.mark.parametrize("frequencies", [[17.0], [18.0], [17.0, 18.0]])
def test_elastic_modes_on_single_and_shared_mesh(frequencies):
    # Independent layer propagator with free surface and decaying half-space.
    # The 17 Hz solve alone is a control. The band uses the 18 Hz grid throughout.
    speeds = {17.0: [195.754862, 326.361857], 18.0: [192.912732, 323.986934]}
    modes = sr.compute_modes(_profile().elastic(), frequencies)
    np.testing.assert_allclose(modes.velocity, [speeds[f] for f in frequencies], rtol=1e-5)
    np.testing.assert_array_equal(modes.attenuation, 0.0)
    assert modes.tracking_ok.all()


@pytest.mark.parametrize("water, guesses", [
    (None, [0.587 + 0.016j, 0.350 + 0.007j]),
    (sr.Water(10.0), [0.661 + 0.016j, 0.359 + 0.008j]),
])
def test_damped_modes_and_sensor_coefficients(water, guesses):
    profile = _profile(water)
    modes = sr.compute_modes(profile, [18.0])
    assert modes.velocity.shape == (1, 2)
    assert modes.tracking_ok.all()
    # Resolve the material law at 18 Hz, then use the independent state-space
    # equations and pole residues. Start from fixed guesses in rad/m.
    resolved = profile.at_frequency(18.0, 0.0)
    omega = 2 * np.pi * 18.0
    for j, guess in enumerate(guesses):
        pole = continuum_root(resolved, guess, omega)
        assert modes.velocity[0, j] == pytest.approx(omega / pole.real, rel=1e-5)
        assert modes.attenuation[0, j] == pytest.approx(pole.imag, rel=1e-4)
        assert modes.complex_wavenumber[0, j].imag == pytest.approx(pole.imag, rel=1e-4)
        for sensor, coefficient in modal_amplitudes(resolved, pole, omega).items():
            if sensor == "p" and water is None:
                continue
            assert modes.amplitude[sensor][0, j] == pytest.approx(coefficient, rel=5e-3, abs=0)


def test_guided_poles_reach_decomposition():
    result = sr.decompose_wavefield(_profile(), [18.0], [10.0, 20.0, 40.0, 60.0])
    assert result.receiver_accepted.all()
    np.testing.assert_allclose(
        result.wavenumbers[0], [0.587377264 + 0.015652191j, 0.349541387 + 0.007216680j],
        rtol=1e-6,
    )
