"""Causal material conventions, search policies, diagnostics and sensor inputs."""
from dataclasses import replace

import numpy as np
import pytest

import sripple as pm
from sripple.profile import complex_moduli


def causal():
    return pm.SeabedProfile.from_arrays(
        [2], [150, 300], [300, 600], [1800, 1900], dp=[.03, .03], ds=[.03, .03],
        damping_model="kjartansson", reference_frequency_hz=.1)


@pytest.mark.parametrize("reverse", [False, True])
def test_bound_policy_and_replay(reverse, tmp_path):
    p = causal()
    f = [80., 5., 80.]
    cache = pm.ElasticReferenceCache()
    fixed = p.halfspace.vs * (1 - 1e-8)
    policies = [fixed, None] if reverse else [None, fixed]
    a, b = [cache.get_or_build(p, f, pm.MeshOptions.for_profile(p, f), vmax=v) for v in policies]
    assert a is not b and cache.stats()["misses"] == 2
    # An explicitly fixed 0.5 m mesh must not be reused for a scaled calculation.
    fixed_grid = cache.get_or_build(p, f, pm.MeshOptions())
    with pytest.raises(ValueError, match="reference"):
        pm.compute_modes(p, f, reference=fixed_grid)
    for i, bound in enumerate(policies):
        ref = (a, b)[i]
        assert cache.get_or_build(p, f, pm.MeshOptions.for_profile(p, f), vmax=bound) is ref
        with pytest.raises(ValueError, match="reference"):
            pm.compute_modes(p, f, reference=(b, a)[i], vmax=bound, strict=True)
        fresh = pm.compute_modes(p, f, vmax=bound, strict=True)
        r = pm.compute_modes(p, f, reference=ref, vmax=bound, strict=True)
        np.testing.assert_array_equal(r.complex_wavenumber, fresh.complex_wavenumber)
        counts = np.isfinite(r.velocity).sum(axis=1)
        np.testing.assert_array_equal(counts, [3, 1, 3] if bound is None else [2, 1, 2])
        name = tmp_path / f"case{i}.npz"
        pm.save_result(r, name)
        saved = pm.load_result(name)
        settings = saved.run_metadata["settings"]
        assert settings["vmax"] == bound
        limits = [p.at_frequency(x).halfspace.vs*(1-1e-8) if bound is None else bound for x in f]
        np.testing.assert_array_equal(settings["effective_vmax_by_frequency"], limits)
        np.testing.assert_array_equal(saved.diagnostics["effective_vmax_by_frequency"], limits)
        repeat = pm.compute_modes(saved.profile, saved.frequency, vmax=settings["vmax"])
        np.testing.assert_array_equal(repeat.velocity, fresh.velocity)


@pytest.mark.parametrize("model", ["kjartansson"])
def test_reference_speeds_and_bulk_loss(model, tmp_path):
    args = {"vs": 200., "vp": 400., "density": 1800., "dp": .12, "ds": .4}
    with pytest.raises(ValueError, match="not passive"):
        pm.HalfSpace(**args)
    with pytest.raises(ValueError, match="not passive"):
        pm.Layer(thickness=3., **args)
    p = pm.SeabedProfile.from_arrays([], [200], [400], [1800], dp=[.12], ds=[.4],
                                    damping_model=model, reference_frequency_hz=20.)
    with pytest.raises(ValueError, match="not passive"):
        replace(p, damping_model="hysteretic")
    with pytest.raises(ValueError, match="at_frequency"):
        complex_moduli(p.halfspace)
    for f in np.linspace(15., 25., 101):
        M, mu = complex_moduli(p.at_frequency(f).halfspace)
        K = M - 4*mu/3
        assert K.real > 2.05e8 and -K.imag > 9.7e6
    with pytest.raises(ValueError, match="Causal material law"):
        pm.compute_modes(p, [20., 100.])
    r = pm.compute_modes(p, [15., 20., 25.], strict=True)
    assert np.isfinite(r.complex_wavenumber).all()
    assert np.isfinite(r.halfspace_decay_ratio).all()
    name = tmp_path / "unequal.npz"
    r.save(name)
    saved = pm.load_result(name)
    assert saved.profile == p
    np.testing.assert_array_equal(r.complex_wavenumber, saved.complex_wavenumber)
    from sripple.notebook.helpers import make_profile
    layered = make_profile([dict(thickness=2., **args)], args, water_depth_m=5.,
                           damping_model=model, reference_frequency_hz=20.)
    assert layered.at_frequency(15.).layers[0].ds == .4



def test_reference_outside_requested_band_does_not_add_a_solver_row():
    p = pm.SeabedProfile.from_arrays([], [200], [400], [1800], dp=[.08], ds=[.4],
                                    damping_model="kjartansson", reference_frequency_hz=20.)
    with pytest.raises(ValueError, match="Causal material law"):
        p.at_frequency(20.)
    r = pm.compute_modes(p, [1.], strict=True)
    assert np.isfinite(r.velocity).all()
    assert r.run_metadata["effective_materials_frequency_hz"] == 20.


def test_actual_dof_and_bounds_for_unsorted_repeated_rows():
    p = pm.SeabedProfile.from_arrays([2.], [125., 350.], [1500., 1800.], [1700., 1900.],
                                    water_depth=8., dp=[.04, .01], ds=[.12, .04],
                                    damping_model="kjartansson", reference_frequency_hz=20.)
    f = [20., 10., 15., 20.]
    a = pm.compute_modes_auto(p, f)
    # The automatic mesh is confirmed with dense QZ even when a fixed mesh
    # qualifies for reduction at the same frequencies. Keep the exact check.
    mesh = pm.MeshOptions(**a.diagnostics["accuracy"]["final_mesh"])
    r = pm.compute_modes(p, f, mesh=mesh, damped_solver="dense")
    assert (a.diagnostics["solver_used"] == "dense").all()
    trial = pm.compute_modes(p, f, mesh=mesh)
    np.testing.assert_allclose(trial.complex_wavenumber, r.complex_wavenumber, rtol=1e-7)
    sizes = r.diagnostics["n_dof_by_frequency"]
    assert len(set(sizes)) > 1 and a.n_dof == max(sizes)
    np.testing.assert_array_equal(a.diagnostics["n_dof_by_frequency"], sizes)
    np.testing.assert_array_equal(a.complex_wavenumber, r.complex_wavenumber)
    np.testing.assert_array_equal(a.diagnostics["effective_vmax_by_frequency"],
                                  r.diagnostics["effective_vmax_by_frequency"])


@pytest.fixture(scope="module")
def modes():
    return pm.compute_modes(causal(), [5.])


@pytest.mark.parametrize("length", [0., -2., np.inf, np.nan, True, np.bool_(False), "2", [2.], 2j])
def test_invalid_gauge(modes, length):
    with pytest.raises(ValueError, match="gauge_length"):
        modes.predominant("exx", length)


def test_valid_gauge(modes):
    a = modes.sensor_amplitude("exx")
    np.testing.assert_allclose(modes.sensor_amplitude("exx", np.float64(2)),
                               a*abs(np.sinc(modes.complex_wavenumber/np.pi)), atol=0, rtol=1e-13)

