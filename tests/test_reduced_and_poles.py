"""Regression tests for the guarded modal solver and short-offset decomposition."""
import numpy as np
import pytest

import sripple as sr
from sripple import _reduced
from sripple.decomposition import _interior_seeds


def test_mixed_damping_at_short_offset():
    d = [.02, .02, .02, .01]
    p = sr.SeabedProfile.from_arrays(
        [10, 20, 30], [600, 500, 800, 1200], [1800, 2400, 2400, 2800],
        [1500, 1900, 1900, 2300], dp=d, ds=d, water_depth=20,
    )
    r = [5., 20., 40., 80.]
    split = sr.decompose_wavefield(p, 20., r, strict=True, retry=False)
    assert split.receiver_accepted.all()
    assert split.receiver_closure_error[0, 0] < 1e-5
    direct = sr.synthetic_sensor_records(p, [20.], r, components="uz", rtol=1e-6)["uz"]
    np.testing.assert_allclose(split.reconstructed, direct, rtol=1e-4)


def test_additional_search_is_bounded_and_scales_with_length():
    a = _interior_seeds(.4, 60., 1., 4., 5.)
    b = _interior_seeds(.04, 600., .1, .4, 50.)
    np.testing.assert_allclose(a, b*10)
    assert _interior_seeds(40., 600., 100., 40., .01).size <= 14400


@pytest.mark.parametrize("small,reason", [(0., "singular_mass"), (1e-12, "ill_conditioned")])
def test_rejected_reduction(small, reason):
    with pytest.raises(_reduced.ReductionRejected, match=reason):
        _reduced.reduced_eig(np.eye(2), np.diag([1., small]))


def marine():
    return sr.SeabedProfile.from_arrays(
        [4], [120, 290], [1500, 1650], [1650, 1850],
        dp=[.02, .01], ds=[.02, .01], water_depth=10,
    )


def test_whole_frequency_recovery(monkeypatch):
    p = marine()
    a = sr.compute_modes(p, [10., 18.], damped_solver="dense")

    def reject(*args):
        raise _reduced.ReductionRejected("backward_error")

    monkeypatch.setattr(_reduced, "reduced_eig", reject)
    b = sr.compute_modes(p, [10., 18.], damped_solver="reduced")
    assert not b.diagnostics["reduced_used"].any()
    assert (b.diagnostics["reduced_fallback_reason"] == "backward_error").all()
    np.testing.assert_array_equal(a.complex_wavenumber, b.complex_wavenumber)


def test_reduced_on_marine_profile():
    a, b = [sr.compute_modes(marine(), [6., 10., 18.], damped_solver=m)
            for m in ("dense", "reduced")]
    assert b.diagnostics["reduced_used"].any()
    np.testing.assert_allclose(a.complex_wavenumber, b.complex_wavenumber, rtol=1e-7)
    for sensor in a.amplitude:
        np.testing.assert_allclose(a.amplitude[sensor], b.amplitude[sensor], rtol=1e-5, atol=1e-19)
