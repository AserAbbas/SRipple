"""Independent deep-water dispersion and adaptive solver regressions."""

import numpy as np
import pytest
from scipy.optimize import brentq, root

import sripple as sr


def scholte_residual(c, vs, vp, rho, water_speed, water_density):
    # Carcione et al. (2018), GJI, doi:10.1093/gji/ggy262, Eqs. 8 and 9.
    # q = c^2 / cs^2. Keep the decaying branches of the three square roots.
    q = (c / vs) ** 2
    vertical_s = np.sqrt(1 - q)
    vertical_p = np.sqrt(1 - (c / vp) ** 2)
    fluid = np.sqrt(1 - (c / water_speed) ** 2)
    return (
        4 * vertical_s * vertical_p
        - (2 - q) ** 2
        - (water_density / rho) * q**2 * vertical_p / fluid
    )


@pytest.mark.parametrize(
    "vs,vp,rho,cw,rw,depth,loss",
    [
        (300.0, 1700.0, 1900.0, 1500.0, 1000.0, 150.0, 0.0),
        (850.0, 2200.0, 2050.0, 1480.0, 1030.0, 170.0, 0.02),
        (2200.0, 4000.0, 2550.0, 1500.0, 1020.0, 600.0, 0.01),
    ],
)
def test_scholte_deep_water(vs, vp, rho, cw, rw, depth, loss):
    # Solve the infinite-fluid equation independently of the layered solver.
    seed = brentq(
        scholte_residual, 0.1 * min(cw, vs), 0.999999 * min(cw, vs), args=(vs, vp, rho, cw, rw)
    )
    factor = np.sqrt(1 - 2j * loss)

    def pair(z):
        value = scholte_residual(complex(*z), vs * factor, vp * factor, rho, cw, rw)
        return value.real, value.imag

    answer = root(pair, [seed, -seed * loss])
    assert answer.success and np.linalg.norm(answer.fun) < 1e-8
    f = np.array([20.0, 30.0])
    ref = 2 * np.pi * f / complex(*answer.x)
    # Only compare finite depths in the deep-water limit.
    assert np.all(np.sqrt(ref**2 - (2 * np.pi * f / cw) ** 2).real * depth > 10)
    p = sr.SeabedProfile((), sr.HalfSpace(vs, vp, rho, dp=loss, ds=loss), sr.Water(depth, cw, rw))
    result = sr.compute_modes(p, f, strict=True)
    np.testing.assert_allclose(result.complex_wavenumber[:, 0].real, ref.real, rtol=2e-5)
    np.testing.assert_allclose(result.attenuation[:, 0], ref.imag, rtol=5e-5, atol=1e-12)
    assert np.all(result.amplitude["p"][:, 0] > 0)


@pytest.mark.parametrize("method", ["sparse", "reduced"])
def test_exploration_confirms_dense_for_each_band(tmp_path, method):
    p = sr.SeabedProfile.from_arrays([], [200.0], [400.0], [1800.0], dp=[0.01], ds=[0.01])
    f = [20.0, 4.0, 20.0]
    trial = sr.compute_modes_auto(p, f, damped_solver=method, source_direction="radial")
    dense = sr.compute_modes_auto(p, f, source_direction="radial", damped_solver="dense")
    history = trial.diagnostics["accuracy"]["bands"]
    assert len(history) == 2
    for band in history:
        solves = band["solve_history"]
        assert any(item[method + "_used"].any() for item in solves[:-1])
        assert solves[-1]["settings"]["damped_solver"] == "dense"
        assert band["converged"]
    for field in ("near_real_discarded", "sparse_fallback", "sparse_used"):
        np.testing.assert_array_equal(trial.diagnostics[field], np.zeros(len(f), int))
    np.testing.assert_allclose(trial.complex_wavenumber, dense.complex_wavenumber, rtol=1e-10)
    for k in ("uz", "ux", "exx"):
        np.testing.assert_allclose(trial.amplitude[k], dense.amplitude[k], rtol=1e-8)
    target = tmp_path / "sparse.npz"
    trial.save(target)
    loaded = sr.load_result(target)
    assert loaded.run_metadata["settings"]["damped_solver"] == method
    assert (
        loaded.diagnostics["accuracy"]["bands"][0]["solve_history"][-1]["settings"]["damped_solver"]
        == "dense"
    )


def test_sparse_cannot_certify_on_budget_exhaustion():
    p = sr.SeabedProfile.from_arrays([], [200.0], [400.0], [1800.0], dp=[0.01], ds=[0.01])
    with pytest.raises(ValueError, match="damped_solver"):
        sr.compute_modes_auto(p, [20.0], damped_solver="unknown")
    a = sr.compute_modes_auto(
        p,
        [20.0],
        accuracy=sr.AccuracyOptions(max_solver_calls=1),
        strict=False,
        damped_solver="sparse",
    )
    assert not a.diagnostics["accuracy"]["converged"]
    assert a.run_metadata["settings"]["status"] == "unverified"
    assert a.diagnostics["sparse_used"][0] == 1


def test_high_loss_falls_back_in_trials():
    p = sr.SeabedProfile.from_arrays([], [250.0], [500.0], [1950.0], dp=[0.12], ds=[0.12])
    result = sr.compute_modes_auto(p, [12.0], damped_solver="sparse")
    trials = result.diagnostics["accuracy"]["bands"][0]["solve_history"]
    assert trials[0]["sparse_fallback"][0] == 1
    assert trials[0]["sparse_fallback_reason"][0] in ("neighbour_gap", "large_prediction")
    assert trials[-1]["settings"]["damped_solver"] == "dense"
