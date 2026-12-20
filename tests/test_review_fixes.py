"""Regression tests for the findings of the 20 October 2026 physics review (F1-F8, DAS gauge)."""
import numpy as np
import pytest

from sripple import (
    MeshOptions,
    SeabedProfile,
    compute_modes,
    fdbf_power,
    hankel_amplitude,
    pick_maximum,
    ricker_spectrum,
    synthetic_vertical_records,
    to_time_domain,
    vertical_green,
)
from sripple.exact import water_stiffness

HS = SeabedProfile.from_arrays([20.0], [300, 300], [1700, 1700], [1900, 1900])
W10 = 2 * np.pi * 10.0


# F1 -------------------------------------------------------------------------
@pytest.mark.parametrize("k", [0.01, 0.10])          # P and S propagating; S only
def test_zero_damping_equals_limit_from_above(k):
    g0 = vertical_green(HS, np.array([k]), W10, damping=0.0)[0]
    g1 = vertical_green(HS, np.array([k]), W10, damping=1e-10)[0]
    assert abs(g0 - g1) <= 1e-6 * abs(g1)


def test_radiation_is_passive():
    """exp(-i w t): power into the medium is (w/2) Im(G) |F|^2, so Im G >= 0
    wherever body waves radiate (k < w/Vs of the half-space)."""
    k = np.linspace(1e-3, 0.999 * W10 / 300, 200)
    assert np.all(vertical_green(HS, k, W10, damping=0.0).imag >= 0)


# F7 -------------------------------------------------------------------------
def test_water_threshold_is_finite_and_continuous():
    prof = SeabedProfile.from_arrays([20.0], [300, 300], [1700, 1700], [1900, 1900], water_depth=50)
    kc = W10 / 1500.0
    g = vertical_green(prof, np.array([kc * (1 - 1e-6), kc, kc * (1 + 1e-6)]), W10)
    assert np.all(np.isfinite(g)) and abs(g[1] - g[0]) < 1e-4 * abs(g[1])
    assert np.isclose(water_stiffness(prof, np.array([kc]), W10)[0], 1000 * W10**2 * 50)


@pytest.mark.parametrize("v", [300.0, 1700.0])
def test_finite_layer_body_wave_thresholds_are_finite(v):
    g = vertical_green(HS, np.array([W10 / v]), W10, damping=0.0)
    assert np.all(np.isfinite(g))


# F3 -------------------------------------------------------------------------
def test_near_field_matches_converged_halfspace_reference():
    """Reference magnitudes from the review (half-space Green function with an
    analytic large-k tail, converged to < 0.001%)."""
    ref = np.array([9.58631e-10, 2.41266e-10, 3.24171e-11])
    U = synthetic_vertical_records(HS, np.array([10.0]), np.array([0.5, 2.0, 20.0]), damping=0.02)[0]
    assert np.allclose(np.abs(U), ref, rtol=1e-3)


def test_near_field_converges_in_wavenumber_range():
    r = np.array([0.5, 2.0, 20.0])
    a = synthetic_vertical_records(HS, np.array([10.0]), r, damping=0.02)[0]
    b = synthetic_vertical_records(HS, np.array([10.0]), r, damping=0.02, k_factor=24.0, taper=0.5)[0]
    assert np.all(np.abs(a - b) <= 1e-3 * np.abs(b))


# F4, F5 ---------------------------------------------------------------------
@pytest.mark.parametrize("f_max", [100.0, 200.0])
@pytest.mark.parametrize("endpoint", ["pad", "legacy"])
def test_inverse_transform_is_normalized(f_max, endpoint):
    f = np.arange(0.25, f_max + 1e-9, 0.25)
    # Leave a zero Nyquist slot so 0.2 s lies exactly on the time grid.
    if endpoint == "pad":
        f = f[:-1]
    t, x = to_time_domain(np.ones((len(f), 1)), f, ricker_spectrum(f, 10.0), delay=0.2, nyquist=endpoint)
    assert abs(np.abs(x).max() - 1.0) < 1e-3
    assert abs(t[np.argmax(np.abs(x[:, 0]))] - 0.2) < 1e-9


@pytest.mark.parametrize("endpoint", ["pad", "legacy"])
def test_complex_wavelet_delay_is_causal(endpoint):
    f = np.arange(0.5, 100.0 + 1e-9, 0.5)                       # 2 s record
    if endpoint == "pad":
        f = f[:-1]
    S = ricker_spectrum(f, 10.0) * np.exp(2j * np.pi * f * 0.2)  # source delayed by 0.2 s
    t, x = to_time_domain(np.ones((len(f), 1)), f, S, nyquist=endpoint)
    assert abs(t[np.argmax(np.abs(x[:, 0]))] - 0.2) < 1e-9


# F2, F6 ---------------------------------------------------------------------
STIFF = SeabedProfile.from_arrays([20.0], [3000, 3000], [5500, 5500], [2700, 2700], water_depth=200)


def test_stiff_seabed_scholte_mode_found_and_mesh_independent():
    exact = hankel_amplitude(STIFF, 30.0, 1495.345)[0]          # exact impedance pole
    for epw in (2, 3, 4, 6):
        v = compute_modes(STIFF, [30.0], mesh=MeshOptions(elements_per_wavelength=epw), amplitudes=False).velocity[0]
        assert np.nanmin(np.abs(v - exact)) / exact < 1e-6


def test_soft_mud_velocity_accuracy():
    mud = SeabedProfile.from_arrays([1.3, 4.2, 3.5], [33, 31, 73, 237], [1462, 1478, 1526, 1779],
                                    [1350, 1580, 1770, 1870], water_depth=70)
    v = compute_modes(mud, [2.0], amplitudes=False).velocity[0, 0]
    exact = hankel_amplitude(mud, 2.0, v)[0]
    assert abs(v / exact - 1) < 1e-5


# F8 -------------------------------------------------------------------------
def test_no_signal_gives_no_pick():
    vel = np.array([100.0, 200.0, 300.0])
    P = fdbf_power(np.zeros((2, 3)), np.array([1.0, 2.0, 3.0]), [10.0, 20.0], vel)
    assert np.all(np.isnan(pick_maximum(P, vel)))
    U = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], complex)
    p = pick_maximum(fdbf_power(U, np.array([1.0, 2.0, 3.0]), [10.0, 20.0], vel), vel)
    assert np.isfinite(p[0]) and np.isnan(p[1])


# DAS gauge length -------------------------------------------------------------
def test_das_gauge_factor():
    prof = SeabedProfile.from_arrays([6, 8], [250, 130, 350], [1600, 1520, 1750], [1900, 1700, 1950], water_depth=10)
    res = compute_modes(prof, [19.0])
    k = res.wavenumber[0]; ok = np.isfinite(k)
    a = res.sensor_amplitude("exx", gauge_length=10.0)[0][ok]
    assert np.allclose(a, res.amplitude["exx"][0][ok] * np.abs(np.sinc(k[ok] * 10.0 / (2 * np.pi))))
    assert np.allclose(res.sensor_amplitude("exx", gauge_length=1e-6), res.amplitude["exx"], equal_nan=True)
    assert res.predominant("exx")[1][0] == 1 and res.predominant("exx", gauge_length=10.0)[1][0] == 3
    with pytest.raises(ValueError):
        res.sensor_amplitude("uz", gauge_length=10.0)
