"""Automatic solver policy, fallback, provenance and dense certification."""
from dataclasses import replace

import numpy as np
import pytest

import sripple as sr
from sripple import _reduced


def uniform():
    return sr.SeabedProfile.from_arrays([], [200.], [400.], [1800.])


def test_auto_kelvin_voigt_crosses_old_threshold_and_round_trips(tmp_path):
    p = replace(uniform(), damping_model="kelvin_voigt", reference_frequency_hz=20.)
    f = [41., 20., 40., 41.]
    result = sr.compute_modes(p, f, damping=.025, n_jobs=2)
    dense = sr.compute_modes(p, f, damping=.025, damped_solver="dense")
    result.save(tmp_path / "mixed.npz")
    saved = sr.load_result(tmp_path / "mixed.npz")
    for r in (result, saved):
        assert r.run_metadata["settings"]["damped_solver"] == "auto"
        diag = r.diagnostics
        np.testing.assert_allclose(diag["max_damping_used"], [.05125, .025, .05, .05125])
        assert (diag["solver_used"] == "reduced").all()
        assert np.all(diag["coupling_ratio"] == 0.)
        assert np.all(diag["roundoff_gap_ratio"] < 1.e-4)
        assert not any(diag["reduced_fallback_reason"])
        np.testing.assert_allclose(r.complex_wavenumber, dense.complex_wavenumber, rtol=1.e-7)


@pytest.mark.parametrize("dp,ds", [([.06, .01], [.02, .01]), ([.03, .03], [.01, .065])])
def test_maximum_includes_p_s_layers_and_halfspace(dp, ds, monkeypatch):
    p = sr.SeabedProfile.from_arrays([4.], [180., 320.], [550., 940.], [1700., 1950.],
                                      dp=dp, ds=ds)
    def reject(*args):
        raise _reduced.ReductionRejected("ill_conditioned")

    monkeypatch.setattr(_reduced, "reduced_eig", reject)
    r = sr.compute_modes(p, [14.], damping=.005)
    assert r.diagnostics["max_damping_used"][0] == max(dp + ds)
    assert r.diagnostics["solver_used"][0] == "dense"
    assert r.diagnostics["reduced_fallback_reason"][0] == "ill_conditioned"


def test_material_overrides_scalar_and_elastic_stays_dense():
    p = sr.SeabedProfile.from_arrays([], [200.], [400.], [1800.], dp=[.01], ds=[.02])
    r = sr.compute_modes(p, [20.], damping=.12)
    assert r.diagnostics["solver_used"][0] == "reduced"
    assert r.diagnostics["max_damping_used"][0] == .02
    e = sr.compute_modes(uniform(), [20.])
    assert e.diagnostics["solver_used"][0] == "dense"
    assert e.diagnostics["max_damping_used"][0] == 0.


def test_auto_rejection_retries_and_manual_choices_survive(monkeypatch):
    p = uniform()
    def reject(*args):
        raise _reduced.ReductionRejected("backward_error")

    monkeypatch.setattr(_reduced, "reduced_eig", reject)
    for loss, method in [(.02, "auto"), (.12, "reduced")]:
        r = sr.compute_modes(p, [10., 20.], damping=loss, damped_solver=method)
        ref = sr.compute_modes(p, [10., 20.], damping=loss, damped_solver="dense")
        assert list(r.diagnostics["reduced_fallback_reason"]) == ["backward_error"] * 2
        assert (r.diagnostics["solver_used"] == "dense").all()
        assert not any(ref.diagnostics["reduced_fallback_reason"])
        np.testing.assert_array_equal(r.complex_wavenumber, ref.complex_wavenumber)
        for k in r.amplitude:
            np.testing.assert_array_equal(r.amplitude[k], ref.amplitude[k])


def test_auto_mesh_checks_end_with_dense(tmp_path):
    r = sr.compute_modes_auto(uniform(), [20., 4., 20.], damping=.01)
    assert r.run_metadata["settings"]["damped_solver"] == "auto"
    r.save(tmp_path / "mesh.npz")
    restored = sr.load_result(tmp_path / "mesh.npz")
    for band in restored.diagnostics["accuracy"]["bands"]:
        history = band["solve_history"]
        for step in history:
            for key in ("solver_used", "reduced_fallback_reason", "coupling_ratio", "roundoff_gap_ratio"):
                assert len(step[key]) == len(band["frequencies"])
        assert any(step["reduced_used"].any() for step in history[:-1])
        assert history[-1]["settings"]["damped_solver"] == "dense"
        assert (history[-1]["solver_used"] == "dense").all()
    assert (r.diagnostics["solver_used"] == "dense").all()
    assert not any(r.diagnostics["reduced_used"])



def test_close_modes_switch_before_damped_reduction(monkeypatch):
    from sripple import tlm
    calls = []
    original = tlm._reduced_eig

    def record(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(tlm, "_reduced_eig", record)
    p = sr.SeabedProfile.from_arrays([10.], [200., 800.], [400., 1600.], [1800.]*2,
                                      dp=[.025, .0063], ds=[.025, .0063])
    mesh = sr.MeshOptions.for_profile(p, [60.], design_frequency_hz=60., n_pml=62, pml_growth=1.25)
    a = sr.compute_modes(p, [37.30], mesh=mesh)
    b = sr.compute_modes(p, [37.30], mesh=mesh, damped_solver="dense")
    assert a.diagnostics["coupling_ratio"][0] >= 1.
    assert np.isnan(a.diagnostics["roundoff_gap_ratio"][0])
    assert a.diagnostics["reduced_fallback_reason"][0] == "modal_coupling"
    assert len(calls) == 1
    np.testing.assert_array_equal(a.complex_wavenumber, b.complex_wavenumber)


def test_coupling_does_not_depend_on_vector_scaling():
    lam = np.array([1., 3.])
    h = np.array([[0., .2], [.8, 0.]])
    for scales in (np.ones(2), np.array([1.e-8, 1.e3])):
        scores = {}
        _reduced.check_coupling(lam, h * scales, scales, scores)
        assert scores["coupling_ratio"] == pytest.approx(.4)
    with pytest.raises(_reduced.ReductionRejected, match="modal_coupling"):
        _reduced.check_coupling(lam, 3*h, np.ones(2), {})


def test_sensitivity_checks_unselected_neighbour_and_scaling():
    lam = np.array([1., 1. + 1.e-13, 2.])
    for scale in (1., 1.e-8, 1.e8):
        eye = np.eye(3)
        scores = {}
        with pytest.raises(_reduced.ReductionRejected, match="spectral_separation"):
            _reduced.check_separation(np.diag(lam)*scale, eye*scale, lam, eye, eye,
                                      np.array([0]), scores)
        _reduced.check_separation(np.diag(lam)*scale, eye*scale, lam, eye, eye,
                                  np.array([2]), scores)
        assert 0 < scores["roundoff_gap_ratio"] < 1.e-4


def test_automatic_target_rejection_preserves_explicit_reduced(monkeypatch):
    def reject(*args):
        raise _reduced.ReductionRejected("spectral_separation")

    monkeypatch.setattr(_reduced, "check_separation", reject)
    p = uniform()
    a = sr.compute_modes(p, [20.], damping=.01, amplitudes=False)
    ref = sr.compute_modes(p, [20.], damping=.01, amplitudes=False, damped_solver="dense")
    fast = sr.compute_modes(p, [20.], damping=.01, amplitudes=False, damped_solver="reduced")
    assert a.diagnostics["reduced_fallback_reason"][0] == "spectral_separation"
    assert fast.diagnostics["solver_used"][0] == "reduced"
    np.testing.assert_array_equal(a.complex_wavenumber, ref.complex_wavenumber)


@pytest.mark.parametrize("scale", [1.e-200, 1., 1.e200])
@pytest.mark.parametrize("score", [.4, 1.2])
def test_coupling_extreme_scales(scale, score):
    # Same dimensionless interaction even when the cross product alone
    # lies outside the range of a double. Include complex cross terms.
    values = scale * np.array([1., 3.])
    h = scale * np.array([[0., 1j * score], [-score, 0.]])
    diag = {}
    with np.errstate(all="raise"):
        if score >= 1.:
            with pytest.raises(_reduced.ReductionRejected, match="modal_coupling"):
                _reduced.check_coupling(values, h, np.ones(2), diag)
        else:
            _reduced.check_coupling(values, h, np.ones(2), diag)
    assert diag["coupling_ratio"] == pytest.approx(score)


def test_undefined_coupling_fails_closed():
    for values, norms in [([1., 1.], [1., 1.]), ([1., 2.], [0., 1.])]:
        diag = {}
        with pytest.raises(_reduced.ReductionRejected, match="modal_coupling"):
            _reduced.check_coupling(np.array(values), np.ones((2, 2)), np.array(norms), diag)
        assert "coupling_ratio" not in diag


def test_reduction_invalid_inputs():
    eye = np.eye(2)
    with pytest.raises(_reduced.ReductionRejected, match="nonfinite_pencil"):
        _reduced.reduced_eig(np.array([[1., np.inf], [0., 1.]]), eye)
    with pytest.raises(_reduced.ReductionRejected, match="zero_vector"):
        _reduced._residual(eye, eye, np.zeros_like(eye), np.ones(2))


@pytest.mark.parametrize("bad_stage", ["nonfinite_reduction", "nonfinite_modes"])
def test_invalid_reduction_is_rejected(bad_stage, monkeypatch):
    solve = _reduced.sla.lu_solve

    def invalid(*args, **kwargs):
        x = solve(*args, **kwargs)
        if bool(kwargs.get("trans")) == (bad_stage == "nonfinite_modes"):
            x[0, 0] = np.nan
        return x

    monkeypatch.setattr(_reduced.sla, "lu_solve", invalid)
    with pytest.raises(_reduced.ReductionRejected, match=bad_stage):
        _reduced.reduced_eig(np.eye(2), np.eye(2))
