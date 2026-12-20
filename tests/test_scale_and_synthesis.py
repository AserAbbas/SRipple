"""Regressions for mesh scaling, damping and inverse transform handling."""

import warnings

import numpy as np
import pytest

import sripple as sr
from sripple import exact, synthetics, tlm


def profile(scale=1.0, wet=False, loss=0.0):
    return sr.SeabedProfile.from_arrays(
        np.array([6.0, 8.0]) * scale,
        [250, 130, 350],
        [500, 260, 700],
        [1800] * 3,
        dp=[loss] * 3,
        ds=[loss] * 3,
        water_depth=10.0 * scale if wet else None,
    )


@pytest.mark.parametrize("wet,loss", [(False, 0.0), (True, 0.0125)])
def test_scale_invariance(wet, loss):
    f = np.array([5.0, 20.0, 40.0, 80.0])
    a = sr.compute_modes(profile(1.0, wet, loss), f)
    b = sr.compute_modes(profile(0.01, wet, loss), 100 * f)
    np.testing.assert_allclose(a.velocity, b.velocity, rtol=1e-6, equal_nan=True)
    np.testing.assert_allclose(
        a.attenuation, b.attenuation * 0.01, rtol=1e-5, atol=1e-10, equal_nan=True
    )
    assert b.diagnostics["mesh"].pml_first_length == pytest.approx(0.05 * 130 / 8000)
    with pytest.warns(UserWarning, match="may lose modes"):
        old = sr.compute_modes(profile(0.01), [8000], mesh=sr.MeshOptions())
    assert old.diagnostics["mesh"].pml_first_length == 0.5


def test_near_real_roots_counted_not_promoted():
    k = np.array([1, 1 + 2e-6j, 1 - 2e-6j, 1 + 0.001j, 7 + 1e-5j])
    valid, n = tlm._elastic_mask(k, 1.0, 0.5, 2.0)
    assert n == 2
    assert valid.tolist() == [True, False, False, False, False]


def test_full_last_bin_and_legacy():
    f = np.arange(1, 4) * 0.5
    y = np.array([1 + 1j, 0, 4 - 3j])
    t, x = sr.to_time_domain(y, f, delay=0.02)
    ref = 2 * f[0] * np.real(np.exp(-2j * np.pi * (t[:, None] - 0.02) * f) @ y)
    np.testing.assert_allclose(x[:, 0], ref, atol=1e-12)
    assert len(t) == 8 and t[1] == 0.25
    t, x = sr.to_time_domain(y[:, None], f, nyquist="legacy")
    np.testing.assert_allclose(x[:, 0], np.fft.irfft(np.r_[0, y.conj()]) * 3)
    assert len(t) == 6
    with pytest.raises(ValueError, match="wavelet"):
        sr.to_time_domain(y, f, wavelet=[1])
    with pytest.raises(ValueError, match="frequencies"):
        sr.to_time_domain([], [])


@pytest.mark.parametrize("solver", [sr.synthetic_sensor_records, sr.synthetic_vertical_records])
def test_fallback_and_floor(solver):
    p = sr.SeabedProfile.from_arrays([], [200], [400], [1800])
    with pytest.raises(ValueError,match="Missing dp/ds in half-space"):
        solver(p, [20], [10.0, 20.0], receiver_floor=0.001, return_info=True)
    a, info = solver(p, [20], [10.0, 20.0], damping=0.02, receiver_floor=0.001, return_info=True)
    b = solver(p, [20], [10.0, 20.0], damping=0.02, receiver_floor=0.001)
    assert info[0]["receiver_floor"] == 0.001
    if isinstance(a, dict):
        a, b = a["uz"], b["uz"]
    np.testing.assert_array_equal(a, b)
    for value in [0.0, True, 2.0, np.nan]:
        with pytest.raises(ValueError, match="receiver_floor"):
            solver(p, [1], [1], damping=0.02, receiver_floor=value)


def test_floor_relative_to_each_observable():
    a, b = np.array([1.0, 0.0]), np.array([1.0, 1e-6])
    assert exact._rel_change(a, b, receiver_floor=0.001) == pytest.approx(0.001)
    d = synthetics._changes({"u": a, "p": a * 100}, {"u": b, "p": b * 100}, {}, "step", None, 0.001)
    assert d == pytest.approx({"u": 0.001, "p": 0.001})


def test_time_warning_and_causal_law():
    p = profile(loss=0.02)
    with pytest.warns(UserWarning, match="noncausal"):
        sr.to_time_domain([1], [1], profile=p)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sr.to_time_domain([1], [1], profile=p.convert_damping_model("kjartansson", 20))


@pytest.mark.parametrize("wet,source", [(False, "vertical"), (True, "radial")])
def test_sparse_modal_pairs_and_cache(wet, source):
    p = profile(wet=wet, loss=0.005)
    f = [5.0, 10.0, 20.0, 10.0]
    ref = sr.elastic_reference(p, f)
    a = sr.compute_modes(p, f, source_direction=source)
    b = sr.compute_modes(p, f, reference=ref, source_direction=source, damped_solver="sparse")
    assert b.diagnostics["sparse_used"].any()
    np.testing.assert_allclose(
        a.complex_wavenumber, b.complex_wavenumber, rtol=1e-7, equal_nan=True
    )
    for key in a.amplitude:
        np.testing.assert_allclose(
            a.amplitude[key], b.amplitude[key], rtol=1e-5, atol=1e-19, equal_nan=True
        )
    assert b.run_metadata["damping_model"] == "hysteretic"
    assert (
        b.diagnostics["near_real_discarded"].tolist()
        == a.diagnostics["near_real_discarded"].tolist()
    )


def test_sparse_high_loss_uses_dense():
    p = profile(loss=0.2)
    a = sr.compute_modes(p, [10.0])
    b = sr.compute_modes(p, [10.0], damped_solver="sparse")
    assert b.diagnostics["sparse_fallback"][0] == 1
    np.testing.assert_array_equal(a.velocity, b.velocity)
    with pytest.raises(ValueError, match="damped_solver"):
        sr.compute_modes(p, [10.0], damped_solver="bad")


def test_design_ceiling_with_explicit_controls():
    p = profile(scale=0.01)
    mesh = sr.MeshOptions.for_profile(p, [200, 300], design_frequency_hz=1000, max_dof=400)
    assert mesh.pml_first_length == pytest.approx(.0065)
    assert mesh.max_dof == 400
    with pytest.raises(ValueError, match="design_frequency_hz"):
        sr.MeshOptions.for_profile(p, [300], design_frequency_hz=200)
    with pytest.raises(ValueError, match="fixed"):
        sr.MeshOptions.for_profile(p, [300], pml_first_length=.05)
