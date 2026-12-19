"""Regression tests for the 20 October 2026 follow-up review of sripple 0.1.1 (U1-U4)."""
import warnings

import numpy as np
import pytest

from sripple import SeabedProfile, synthetic_vertical_records, fdbf_power, pick_maximum
from sripple import exact

THIN = SeabedProfile.from_arrays([1.0], [33, 300], [1500, 1700], [1600, 1900], water_depth=10)


def _fixed(profile, f, r, k_max, n_k, damping=0.02):
    w = 2 * np.pi * f
    return synthetic_vertical_records(profile, np.array([f]), np.asarray(r, float), damping=damping,
                                      v_floor=w / k_max, n_k=n_k)[0]


# U1: range convergence for a thin soft surface layer --------------------------
@pytest.mark.slow
def test_thin_soft_layer_range_converges():
    """Default must match a reference converged separately in range and spacing
    (k_max = 768 w / Vs_min, 1.5 M samples); version 0.1.1 was off by ~3000% at 5 m."""
    U, info = synthetic_vertical_records(THIN, np.array([1.0]), np.array([5.0, 20.0]), damping=0.02,
                                         return_info=True)
    ref = _fixed(THIN, 1.0, [5.0, 20.0], 768 * 2 * np.pi / 33.0, 1_536_000)
    assert np.all(np.abs(U[0] - ref) <= 2e-4 * np.abs(ref))
    assert info[0]["range_converged"] and info[0]["step_converged"]
    assert U[0][0].real < 0                       # sign of the converged real part at 5 m


def test_reviewer_fixed_grid_is_reproduced():
    """With the reviewer's grid (k_factor 384, 192 000 samples) the reviewer's values are reproduced."""
    U = _fixed(THIN, 1.0, [5.0, 20.0], 384 * 2 * np.pi / 33.0, 192_000)
    ref = np.array([-4.638054 + 1.186018j, 2.039309 + 1.402239j]) * 1e-11
    assert np.allclose(U, ref, rtol=2e-6)


# U2: narrow fluid-coupled pole ------------------------------------------------
def test_coupled_pole_spacing_converges():
    # Preserve the independent review's complex moduli exactly. Its speeds
    # were v*(1-i*d), so the storage speed is v*sqrt(1-d^2) and the
    # loss-to-storage ratio is 2*d/(1-d^2).
    d = 0.02
    scale = np.sqrt(1-d*d)
    prof = SeabedProfile.from_arrays([0.1], [3000*scale]*2, [5500*scale]*2,
                                     [2700]*2, water_depth=200)
    U, info = synthetic_vertical_records(prof, np.array([30.0]), np.array([100.0]),
                                         damping=d/(1-d*d), return_info=True)
    ref = (1.378669 + 4.399541j) * 1e-14             # review, finest fixed-endpoint grid
    assert abs(U[0, 0] - ref) <= 5e-4 * abs(ref)     # v0.1.1 default: 3.8 %
    assert info[0]["step_converged"]


# U3: zero damping is rejected -------------------------------------------------
@pytest.mark.parametrize("d", [0.0, -0.01])
def test_nonpositive_damping_rejected(d):
    with pytest.raises(ValueError, match="damping > 0"):
        synthetic_vertical_records(THIN, np.array([1.0]), np.array([5.0]), damping=d)


def test_nonconvergence_warns():
    with pytest.warns(RuntimeWarning, match="not converged"):
        synthetic_vertical_records(THIN, np.array([1.0]), np.array([5.0]), damping=0.02, max_refine=1)


# U4: insufficient spatial information -----------------------------------------
def test_single_surviving_trace_gives_no_pick():
    v = np.array([100.0, 200.0, 300.0])
    P = fdbf_power(np.array([[0, 1, 0]], complex), np.array([0.0, 10.0, 20.0]), np.array([10.0]), v)
    assert np.all(np.isnan(P)) and np.isnan(pick_maximum(P, v)[0])


def test_coincident_receivers_give_no_pick():
    v = np.array([100.0, 200.0, 300.0])
    P = fdbf_power(np.ones((1, 3), complex), np.array([5.0, 5.0, 5.0]), np.array([10.0]), v)
    assert np.isnan(pick_maximum(P, v)[0])


def test_constant_power_row_gives_no_pick():
    assert np.isnan(pick_maximum(np.ones((1, 4)), np.array([1.0, 2.0, 3.0, 4.0]))[0])


def test_three_receivers_still_pick():
    v = np.arange(100.0, 401.0, 5.0); r = np.array([0.0, 10.0, 20.0]); f = 10.0
    U = np.exp(1j * 2 * np.pi * f * r / 250.0)[None, :]
    assert abs(pick_maximum(fdbf_power(U, r, np.array([f]), v), v)[0] - 250.0) <= 10.0


# documentation -----------------------------------------------------------------
def test_water_stiffness_docstring_sign():
    assert "(1 - (nu H)^2 / 3)" in exact.water_stiffness.__doc__


# P2 (review of 0.1.2): flatness is judged over all finite bins, zeros included ----
V3 = np.array([100.0, 200.0, 300.0])


def test_single_positive_peak_is_picked():
    assert pick_maximum(np.array([[0.0, 1.0, 0.0]]), V3)[0] == 200.0


def test_all_zero_row_gives_no_pick():
    assert np.isnan(pick_maximum(np.zeros((1, 3)), V3)[0])


def test_genuinely_constant_row_gives_no_pick():
    assert np.isnan(pick_maximum(np.full((1, 3), 2.5), V3)[0])


def test_non_finite_bins_are_ignored():
    assert pick_maximum(np.array([[np.nan, 2.0, 1.0]]), V3)[0] == 200.0
