"""Check solver decisions that must remain safe when a numerical check fails."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad_vec

import sripple as sr
from sripple import _love_matching as matching
from sripple import _sparse_target, adaptive, decomposition, love, synthetics


def halfspace():
    return sr.SeabedProfile(
        (),
        sr.HalfSpace(250.0, 500.0, 1800.0, 0.02, 0.02),
        sr.Water(10.0),
        damping_model="kjartansson",
        reference_frequency_hz=20.0,
    )


@pytest.mark.parametrize("method", ["auto", "split"])
@pytest.mark.parametrize("info", [True, False])
def test_vertical_failure_is_visible_with_or_without_diagnostics(method, info):
    args = (halfspace(), [20.0], [1.0, 5.0, 20.0])
    kw = {"max_refine": 1, "rtol": 1e-4, "integration": method, "return_info": info}
    with pytest.raises(synthetics.SyntheticConvergenceError):
        sr.synthetic_sensor_records(*args, **kw)
    with pytest.warns(RuntimeWarning, match="not converg|not verified"):
        result = sr.synthetic_sensor_records(*args, strict=False, **kw)
    if info:
        result, rows = result
        assert not (rows[0]["range_converged"] and rows[0]["step_converged"])
    assert np.isfinite(result["uz"]).all()


@pytest.mark.parametrize("method", ["auto", "split"])
def test_verified_vertical_has_no_warning_or_change(method):
    args = (halfspace(), [20.0], [1.0, 5.0, 20.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ref = sr.synthetic_sensor_records(*args, integration=method)
        out, checks = sr.synthetic_sensor_records(
            *args, integration=method, strict=False, return_info=True
        )
    assert checks[0]["range_converged"] and checks[0]["step_converged"]
    np.testing.assert_array_equal(ref["uz"], out["uz"])


def test_non_strict_preserves_nested_warning(monkeypatch):
    original = synthetics.ex.synthetic_vertical_records

    def wrapped(*args, **kwargs):
        warnings.warn("unexpected source warning", UserWarning)
        return original(*args, **kwargs)

    monkeypatch.setattr(synthetics.ex, "synthetic_vertical_records", wrapped)
    with pytest.warns(UserWarning, match="unexpected source warning"):
        sr.synthetic_sensor_records(halfspace(), [20.0], [20.0], strict=False)


def test_unflagged_warning_gap(monkeypatch):
    def failed(*args, **kwargs):
        return np.zeros((1, 1), complex), [
            {"range_converged": True, "step_converged": False}
        ]

    monkeypatch.setattr(synthetics.ex, "synthetic_vertical_records", failed)
    with pytest.warns(RuntimeWarning, match="not verified"):
        sr.synthetic_sensor_records(halfspace(), [20.0], [20.0], strict=False)


def layer():
    return sr.SeabedProfile.from_arrays(
        [10.0],
        [200.0, 600.0],
        [600.0, 1800.0],
        [1800.0] * 2,
        dp=[0.01] * 2,
        ds=[0.01] * 2,
    )


def test_layered_poles_contour_and_independent_wavenumber_integral():
    p = layer()
    r = [20.0, 1.0, 5.0, 20.0]
    a = sr.decompose_wavefield(p, 5.0, r)
    b = sr.decompose_wavefield(p, 5.0, r, contour="vertical")
    direct = sr.synthetic_sensor_records(p, [5.0], r, integration="split", rtol=1e-6)[
        "uz"
    ]
    for wave in (a, b):
        assert wave.accepted.all() and wave.receiver_accepted.all()
        assert np.linalg.norm(wave.additional_poles) > 0.5 * np.linalg.norm(wave.total)
        np.testing.assert_allclose(wave.reconstructed, direct, rtol=2e-4, atol=0)
    # The assignment to individual cuts depends on contour. The Rayleigh pole
    # and the sum of the remaining terms must be invariant.
    np.testing.assert_allclose(a.rayleigh, b.rayleigh, rtol=2e-6, atol=0)
    np.testing.assert_allclose(
        a.branch_sum + a.additional_poles,
        b.branch_sum + b.additional_poles,
        rtol=2e-4,
        atol=0,
    )


@pytest.mark.parametrize("factor", [0, 2])
def test_missing_or_double_counted_poles_cannot_pass(monkeypatch, factor):
    real = decomposition._other_poles

    def inaccurate(*args):
        return factor * real(*args)

    monkeypatch.setattr(decomposition, "_other_poles", inaccurate)
    with pytest.raises(sr.DecompositionError, match="Unresolved"):
        sr.decompose_wavefield(layer(), 5.0, [1.0, 5.0], retry=False)
    with pytest.warns(RuntimeWarning, match="Unresolved"):
        w = sr.decompose_wavefield(layer(), 5.0, [1.0, 5.0], retry=False, strict=False)
    assert not w.accepted.any() and not w.receiver_accepted.all()


def test_retry_respects_order_duplicates_and_poles(monkeypatch):
    p = sr.SeabedProfile((), sr.HalfSpace(200.0, 400.0, 1800.0, 0.0125, 0.0125))
    offsets = [20.0, 1.0, 12.0, 7.0, 5.0, 15.0, 20.0]
    expected = sr.decompose_wavefield(p, 20.0, offsets)
    real = decomposition._one
    wrong = False

    def small_grid(model, f, r, *args):
        if len(r) > 1:
            raise decomposition._GridLimit("test grid budget")
        row = real(model, f, r, *args)
        return (row[0] * 1.01, *row[1:]) if wrong and r[0] == 1 else row

    monkeypatch.setattr(decomposition, "_one", small_grid)
    actual = sr.decompose_wavefield(p, 20.0, offsets)
    assert actual.receiver_accepted.all() and actual.retried.all()
    for key in ("p", "sv", "rayleigh", "total", "additional_poles"):
        np.testing.assert_allclose(
            getattr(actual, key), getattr(expected, key), rtol=2e-4, atol=0
        )
    with pytest.raises(decomposition._GridLimit):
        sr.decompose_wavefield(p, 20.0, offsets, retry=False)
    wrong = True
    with pytest.raises(sr.DecompositionError, match="Modal poles changed"):
        sr.decompose_wavefield(p, 20.0, offsets)


def contrast():
    return sr.SeabedProfile.from_arrays(
        [10.0],
        [200.0, 800.0],
        [400.0, 1600.0],
        [1800.0] * 2,
        dp=[0.025, 0.0063],
        ds=[0.025, 0.0063],
    )


def test_love_rescue_preserves_resolved_modes_and_rejects_duplicates():
    p, f, opt = contrast(), 28.0, love.LoveOptions()
    row, _, ok = love._solve_frequency(p, 2 * np.pi * f, f, 0.0, opt, True)
    assert ok and len(row) == 3 and all(x["accepted"] for x in row)
    damaged = row[:-1] + [dict(row[-1], status="unresolved", accepted=False, qh=None)]
    repaired, check = love._rescue_frequency(p, f, 0.0, opt, True, damaged)
    assert check["applied"] and check["recovered_ranks"] == [2]
    assert all(repaired[j] is row[j] for j in [0, 1])
    for key in ("k", "coefficient"):
        np.testing.assert_allclose(repaired[2][key], row[2][key], rtol=2e-6, atol=0)
    for replacement in (row[0]["tracked"], row[-1]["tracked"], 3 * row[1]["tracked"]):
        damaged[1] = dict(row[1], tracked=replacement)
        recovered, diag = love._rescue_frequency(p, f, 0.0, opt, True, damaged)
        assert recovered is None and not diag["applied"]


@pytest.mark.parametrize("trial_solver", ["sparse", "reduced"])
def test_close_modes_preserve_wavenumbers_and_amplitudes(trial_solver):
    f = [37.35, 37.25, 37.30, 37.35]
    mesh = sr.MeshOptions.for_profile(
        contrast(), [60.0], design_frequency_hz=60.0, n_pml=62, pml_growth=1.25
    )
    a, b = [
        sr.compute_modes(contrast(), f, mesh=mesh, damped_solver=m, strict=True)
        for m in ("dense", trial_solver)
    ]
    np.testing.assert_allclose(a.complex_wavenumber, b.complex_wavenumber, rtol=1e-7)
    for sensor in a.amplitude:
        np.testing.assert_allclose(
            a.amplitude[sensor], b.amplitude[sensor], rtol=1e-5, atol=1e-19
        )
    for x in (a, b):
        ordered = x.sorted_by_velocity()
        assert np.all(ordered.velocity[:, 4] < ordered.velocity[:, 5])
        np.testing.assert_array_equal(x.complex_wavenumber[0], x.complex_wavenumber[-1])


def test_sparse_singular_shift_falls_back_to_dense(monkeypatch):
    p = sr.SeabedProfile((), sr.HalfSpace(200.0, 400.0, 1800.0, 0.01, 0.01))
    ref = sr.compute_modes(p, [12.0], damped_solver="dense")

    def fail(*args, **kwargs):
        raise RuntimeError("singular shift")

    monkeypatch.setattr(_sparse_target, "splu", fail)
    r = sr.compute_modes(p, [12.0], damped_solver="sparse")
    assert r.diagnostics["sparse_fallback_reason"][0] == "singular_shift"
    np.testing.assert_allclose(ref.complex_wavenumber, r.complex_wavenumber, rtol=1e-9)
    for key in ref.amplitude:
        np.testing.assert_allclose(
            r.amplitude[key], ref.amplitude[key], rtol=1e-8, atol=1e-19
        )


def test_automatic_failed_trial_retries_dense(monkeypatch):
    p = sr.SeabedProfile((), sr.HalfSpace(200.0, 400.0, 1800.0, 0.01, 0.01))
    real = adaptive.compute_modes
    calls = []

    def trial(*args, **kwargs):
        calls.append(kwargs)
        result = real(*args, **kwargs)
        if len(calls) == 1:
            result.diagnostics["n_failed"][0] = 1
        return result

    monkeypatch.setattr(adaptive, "compute_modes", trial)
    recovered = sr.compute_modes_auto(p, [12.0], damped_solver="sparse")
    assert (
        calls[1]["damped_solver"] == "dense"
        and calls[1]["continuation_max_solves"] == 512
    )
    assert recovered.diagnostics["accuracy"]["converged"]
    reference = sr.compute_modes_auto(p, [12.0], damped_solver="dense")
    np.testing.assert_allclose(
        reference.complex_wavenumber, recovered.complex_wavenumber, rtol=1e-8
    )
    for key in reference.amplitude:
        np.testing.assert_allclose(
            recovered.amplitude[key], reference.amplitude[key], rtol=1e-7, atol=1e-19
        )


def test_reciprocal_search_recovers_after_empty_determinant_scan(monkeypatch):
    # Simulate an empty first scan. All subsequent Green function evaluations
    # and the real-axis comparison use the original physical model.
    offsets = [1.0, 5.0, 20.0]
    p = layer()
    reference = sr.decompose_wavefield(p, 5.0, offsets)
    original = decomposition._response
    attempts = {"empty": 0, "reciprocal": 0}

    def response(*args, **kw):
        if kw.get("determinant") and not attempts["reciprocal"]:
            attempts["empty"] += 1
            return np.ones_like(args[2], dtype=complex)
        if "determinant" in kw and not kw["determinant"] and attempts["empty"]:
            attempts["reciprocal"] += 1
        return original(*args, **kw)

    # Isolate fault injection from the independent integrations and guided modes.
    real_scan = decomposition._other_poles

    def scan(*args):
        with monkeypatch.context() as local:
            local.setattr(decomposition, "_response", response)
            return real_scan(*args)

    monkeypatch.setattr(decomposition, "_other_poles", scan)
    out = sr.decompose_wavefield(p, 5.0, offsets, retry=False)
    assert attempts["empty"] and attempts["reciprocal"] and out.accepted.all()
    np.testing.assert_allclose(
        out.additional_poles, reference.additional_poles, rtol=1e-4, atol=0
    )
    for key in ("rayleigh", "p", "sv"):
        np.testing.assert_allclose(
            getattr(out, key), getattr(reference, key), rtol=1e-7, atol=0
        )


@pytest.mark.parametrize("x", [0j, 1e-7 + 3e-7j, 0.0007j, 0.0008 + 0.0003j, 0.0009999])
def test_small_sh_argument_against_separate_quadrature(x):
    # Manufactured SH field, testing the integral only, not the eigenvalue.
    h, mu, a, b = 2.0, 5.0 + 0.2j, 1 + 0.23j, -0.6 + 0.1j

    def displacement(z):
        s = z / h - 0.5
        odd = s if x == 0 else np.sinh(s * x) / x
        return np.exp(-abs(x.real) / 2) * (a * np.cosh(s * x) + b * odd)

    boundary = SimpleNamespace(
        layers=[(SimpleNamespace(thickness=h), mu, x / h, 1, None)],
        scale=1.0,
        mu_h=7.0,
        half_norm=1.0,
        qh=1.0,
        surface_displacement=lambda _: displacement(0.0),
    )
    val, _ = matching.residue(boundary, np.array([a, b, 0.4]), love.LoveOptions())
    integral = (
        quad_vec(lambda z: mu * displacement(z) ** 2, 0, h, epsrel=1e-12)[0]
        + 7.0 * 0.4**2 / 2
    )
    assert val == pytest.approx(abs(displacement(0.0) ** 2 / (2 * integral)), rel=1e-11)


@pytest.mark.parametrize("law", ["hysteretic", "kelvin_voigt", "kjartansson"])
@pytest.mark.parametrize("wet", [False, True])
def test_fixed_range_automatic_spacing_matches_finer_grid(law, wet):
    p = sr.SeabedProfile(
        (),
        halfspace().halfspace,
        sr.Water(10.0) if wet else None,
        damping_model=law,
        reference_frequency_hz=None if law == "hysteretic" else 20.0,
    )
    for hz in (10.0, 30.0):
        args = (p, [hz], [20.0, 40.0, 80.0])
        u, rows = sr.synthetic_vertical_records(
            *args, v_floor=20.0, rtol=1e-5, return_info=True
        )
        fine = sr.synthetic_vertical_records(
            *args, v_floor=20.0, n_k=4 * rows[0]["n_k"]
        )
        assert rows[0]["step_converged"]
        np.testing.assert_allclose(u, fine, rtol=1e-5, atol=0)
        assert synthetics.ex.static_compliance(p, frequency_hz=hz) == pytest.approx(
            synthetics.ex.static_compliance(p.at_frequency(hz, 0.0)), abs=0, rel=1e-12
        )
