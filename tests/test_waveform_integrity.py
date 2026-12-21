"""Guard grid controls, signed elastic thresholds and callback diagnostics."""

import numpy as np
import pytest

import sripple as sr


def _profile():
    return sr.SeabedProfile((), sr.HalfSpace(200., 400., 1800., .02, .02))


@pytest.mark.parametrize("options, field", [
    ({"frequency": True}, "frequency"),
    ({"center_time": np.bool_(True)}, "center_time"),
    ({"peak_force": [1000.]}, "peak_force"),
    ({"amplitude_floor": False}, "amplitude_floor"),
    ({"kind": "chirp", "chirp_start": np.bool_(True)}, "chirp_start"),
    ({"kind": "sine_burst", "duration": True}, "duration"),
    ({"kind": "ormsby", "ormsby_corners": [True, 3, 12, 20]}, "ormsby_corners"),
])
def test_source_requires_physical_numbers(options, field):
    with pytest.raises(ValueError, match=field):
        sr.prepare_source(**options)


@pytest.mark.parametrize("field, value", [
    ("max_refine", True), ("max_samples", np.array([50000])),
    ("k_factor", np.inf), ("k_factor", 0), ("n_k", 15),
    ("taper", -0.1), ("taper", 1.2), ("v_floor", False),
])
def test_integration_controls_are_checked_before_solver_selection(field, value):
    with pytest.raises(ValueError, match=field):
        sr.synthetic_vertical_records(_profile(), [20.], [2.], **{field: value})


def test_fixed_grid_minimum_sample_count_and_disabled_checks():
    _, rows = sr.synthetic_vertical_records(
        _profile(), [20.], [2.], v_floor=50., n_k=np.int64(16), return_info=True,
    )
    assert rows[0]["n_k"] == 16
    assert rows[0]["step_converged"] is None
    assert rows[0]["range_converged"] is None


def test_signed_impedance_off_diagonals_at_elastic_thresholds():
    p = sr.SeabedProfile.from_arrays(
        [3.], [200., 600.], [400., 1600.], [1800., 2100.], dp=[0., 0.],
    )
    w = 2*np.pi*20
    k = w / np.array([200., 400.])
    pos = sr.seabed_impedance(p, k, w)
    neg = sr.seabed_impedance(p, -k, w)
    np.testing.assert_allclose(neg, pos * [[1., -1.], [-1., 1.]], rtol=1e-9)


@pytest.mark.parametrize("method, depth", [("split", 0.), ("contour", 0.), ("auto", 2.)])
def test_gauge_scope_is_explicit(method, depth):
    def gauge(data, f):
        return {"gauge": np.diff(data["ux"]) / 2}

    def all_measurements(data, f):
        return {**data, **gauge(data, f)}

    def run(fn):
        return sr.synthetic_sensor_records(
            _profile(), [20., 20.], [20., 22., 24.], receiver_depth_m=depth,
            components="ux", integration=method, observables=fn, return_info=True,
        )

    for fn, expected in [(None, ["ux"]), (gauge, ["gauge"]), (all_measurements, ["ux", "gauge"])]:
        response, rows = run(fn)
        assert list(response) == ["ux"]
        assert rows[0]["checked_observables"] is not rows[1]["checked_observables"]
        for row in rows:
            assert row["checked_observables"] == expected
            assert row["convergence_scope"] == ("callback_outputs_only" if fn else "components")
