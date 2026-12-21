"""Physical invariants, typed inputs and output integrity for SRipple."""

import copy

import numpy as np
import pytest

import sripple as sr
from sripple.notebook import helpers as ui
from sripple.notebook import session
from sripple.notebook import simulation as sim


def make(values, dtype, route, loss):
    vs, vp, rho = map(dtype, values)
    if route == "array":
        return sr.SeabedProfile.from_arrays([], [vs], [vp], [rho], dp=[loss], ds=[loss])
    data = dict(vs=vs, vp=vp, density=rho, dp=loss, ds=loss)
    if route == "notebook":
        return ui.make_profile([], data, water_depth_m=None)
    return sr.SeabedProfile((), sr.HalfSpace(**data))


@pytest.mark.parametrize("route", ["direct", "array", "notebook"])
def test_accepted_modes_and_split(route):
    def outputs(dtype):
        p = make([300, 1600, 1800], dtype, route, 0.02)
        a = sr.compute_modes_auto(p, [20], strict=True)
        b = sr.decompose_wavefield(p, [20], [20])
        assert b.receiver_accepted.all()
        return a.velocity, a.attenuation, b.total

    control = outputs(float)
    trial = outputs(np.int32)
    for a, b in zip(control, trial):
        np.testing.assert_allclose(a, b, rtol=1.0e-8, atol=0)


@pytest.mark.parametrize("route", ["direct", "array", "notebook"])
def test_accepted_waveforms(route):
    def outputs(dtype):
        p = make([250, 1750, 2000], dtype, route, 0.02)
        result, info = sr.synthetic_sensor_records(
            p, [20.0], [2.0, 10.0], components=("ux", "uz"), return_info=True
        )
        assert info[0]["range_converged"] and info[0]["step_converged"]
        return result["uz"]

    z = outputs(float)
    y = outputs(np.int32)
    np.testing.assert_allclose(z, y, rtol=1.0e-8, atol=0)


def test_no_extra_elastic_modes():
    def modes(dtype):
        return sr.compute_modes(
            make([600, 1500, 1800], dtype, "direct", 0.0), [20]
        ).velocity

    np.testing.assert_allclose(modes(float), modes(np.float32), rtol=1.0e-7, atol=0)


def test_redundant_layer():
    p = sr.SeabedProfile.from_arrays(
        [0.05], [200.0, 200.0], [400.0, 400.0], [1800.0, 1800.0], ds=[0.025, 0.025]
    )
    bare = make([200, 400, 1800], float, "direct", 0.025)
    baseline = sr.decompose_wavefield(bare, [20], [5.0, 20.0, 80.0])
    result = sr.decompose_wavefield(p, [20], [5.0, 20.0, 80.0])
    assert result.receiver_accepted.all()
    np.testing.assert_allclose(result.total, baseline.total, rtol=1.0e-4, atol=0)


def test_equal_shear_distinct_p():
    p = sr.SeabedProfile.from_arrays(
        [5.0], [200.0, 200.0], [500.0, 400.0], [1800.0, 1800.0], ds=[0.0, 0.0]
    )
    assert sr.decompose_wavefield(p, [20], [5.0, 20.0, 80.0]).receiver_accepted.all()


def test_no_axis_aliasing():
    p = make([200, 400, 1800], float, "direct", 0.02)
    f = np.array([20.0])
    r = np.array([5.0, 10.0])
    out = sr.decompose_wavefield(p, f, r)
    f *= 2
    r += 100
    np.testing.assert_array_equal(out.frequency, [20.0])
    np.testing.assert_array_equal(out.offsets, [5.0, 10.0])


@pytest.mark.parametrize("speed", [200.0, 400.0])
def test_green_symmetry(speed):
    p = sr.SeabedProfile.from_arrays(
        [3.0], [200.0, 600.0], [400.0, 1600.0], [1800.0, 2100.0], dp=[0.0, 0.0]
    )
    w = 2 * np.pi * 20
    v = sr.vertical_green(p, [w / speed, -w / speed], w)
    np.testing.assert_allclose(v[0], v[1], rtol=1.0e-7, atol=0)


def test_reject_zero_of_green():
    p = sr.SeabedProfile.from_arrays(
        [5.0], [150.0, 600.0], [320.0, 1200.0], [1800.0, 2100.0], dp=[0.0, 0.0]
    )
    assert sr.hankel_amplitude(p, 20.0, 289.44)[0] == pytest.approx(
        289.4428319, abs=1.0e-5
    )
    with pytest.raises(ValueError):
        sr.hankel_amplitude(p, 20.0, 278.6)


@pytest.mark.parametrize(
    "kw", [dict(n_k=3.7), dict(v_floor=-20), dict(n_k=-5, v_floor=100)]
)
def test_reject_invalid_grid(kw):
    p = make([200, 400, 1800], float, "direct", 0.02)
    with pytest.raises((TypeError, ValueError)):
        sr.synthetic_vertical_records(p, [20.0], [10.0], **kw)


def test_bool_not_frequency():
    with pytest.raises((TypeError, ValueError)):
        session.grid([True, 10, 20], "FREQUENCIES_HZ")


def run(**kw):
    p = make([200, 400, 1800], float, "direct", 0.02)
    source = sr.prepare_source(
        "sinusoid",
        record_duration=1,
        sample_interval=0.005,
        max_frequency=24,
        peak_force=1,
        center_time=0.25,
        frequency=10,
    )
    groups = [dict(type="vertical_displacement", x_m=[2.0, 4.0, 6.0, 8.0], depth_m=5.0)]
    return sim.run_simulation(p, groups, source, source_depth_m=3.0, **kw)


@pytest.mark.parametrize("dest", ["native", "csv"])
@pytest.mark.parametrize("key", ["source_depth_m", "depth_m"])
def test_reject_missing_geometry(tmp_path, dest, key):
    result = copy.deepcopy(run())
    (result if key == "source_depth_m" else result["groups"][0]).pop(key)
    with pytest.raises(ValueError):
        if dest == "native":
            sim.export_simulation(result, tmp_path)
        else:
            sr.export_waveforms(result, tmp_path, formats=["csv"])


def test_valid_scalar_serializes(tmp_path):
    sim.export_simulation(run(max_seconds=np.int64(30)), tmp_path)


def test_cache_validation():
    cache = sim.ResponseCache()
    with pytest.raises((TypeError, ValueError)):
        run(rtol="0.0001")
    run(cache=cache)
    with pytest.raises((TypeError, ValueError)):
        run(cache=cache, rtol="0.0001")
