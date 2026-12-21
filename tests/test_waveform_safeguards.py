"""Convergence and native archive checks for surface and depth calculations."""
import json

import numpy as np
import pytest

import sripple as sr
from sripple.synthetics import _observe
from sripple.waveform_io import WaveformExportError


def _solid():
    return sr.SeabedProfile((), sr.HalfSpace(250., 750., 1800., .02, .02))


@pytest.mark.parametrize("mode,depth", [("split", 0.), ("contour", 0.), ("auto", 3.)])
def test_finite_gauge_callback_ownership(mode, depth):
    buf = np.empty(2, complex)

    def fresh(data, f):
        return {"strain": np.diff(data["ux"]) / 2}

    def reuse(data, f):
        np.subtract(data["ux"][1:], data["ux"][:-1], out=buf)
        buf[:] /= 2
        return {"strain": buf}

    def inplace(data, f):
        u = data["ux"]
        u[1:] -= u[:-1]
        u[1:] /= 2
        return {"strain": u[1:]}

    def run(fn):
        return sr.synthetic_sensor_records(
            _solid(), [10.], [20., 22., 24.], components="ux",
            source_depth_m=depth, receiver_depth_m=depth,
            observables=fn, integration=mode, return_info=True,
        )

    ref, checks = run(fresh)
    for transform in (reuse, inplace):
        field, diagnostics = run(transform)
        np.testing.assert_array_equal(field["ux"], ref["ux"])
        assert diagnostics[0]["n_k"] == checks[0]["n_k"]
        assert diagnostics[0]["step_change"] == checks[0]["step_change"]
        assert diagnostics[0]["range_change"] == checks[0]["range_change"]


def test_observable_key_collision():
    with pytest.raises(ValueError, match="distinct"):
        _observe(np.ones((1, 2)), ["ux"], 1., lambda data, f: {1: data["ux"], "1": data["ux"]})


@pytest.mark.parametrize("solver", [sr.synthetic_sensor_records, sr.synthetic_vertical_records])
@pytest.mark.parametrize("value", [True, np.bool_(True), [1.e-4]])
def test_waveform_relative_tolerance(solver, value):
    with pytest.raises(ValueError, match="rtol"):
        solver(_solid(), np.array([10.]), np.array([20., 22.]), rtol=value)


@pytest.mark.parametrize("hz,force", [(.5, "vertical"), (12., "vertical"), (12., "radial")])
def test_wet_shallow_interface(hz, force):
    layers, half, water = (
        ([(3., 105., 1490., 1620.), (9., 260., 1600., 1780.)], (680., 1900., 2100.), 30.)
        if hz == .5 else
        ([(.08, 120., 1450., 1590.), (.3, 240., 1530., 1690.)], (490., 1640., 2000.), 2.)
    )
    profile = sr.SeabedProfile(
        tuple(sr.Layer(*layer, .02, .02) for layer in layers),
        sr.HalfSpace(*half, .02, .02), sr.Water(water)
    )
    args = dict(profile=profile, frequencies=[hz], offsets=[.5, 3., 20., 80.],
                source_direction=force, components=("ux", "uz", "exx", "p"), return_info=True)
    result, info = sr.synthetic_sensor_records(**args)
    tight, _ = sr.synthetic_sensor_records(**args, integration="contour", rtol=1.e-7)
    assert info[0]["n_k"] < 20000
    for component in result:
        np.testing.assert_allclose(result[component], tight[component], rtol=1.e-4, atol=0.)


@pytest.mark.parametrize("missing", ["receiver", "source", "checksum_only", "legacy"])
def test_depth_metadata(tmp_path, missing):
    prefix = "group_0_"
    arrays = {"time_s": np.arange(10) * .01, prefix+"traces": np.ones((10, 2)),
              prefix+"x_m": np.array([2., 4.]), prefix+"offset_m": np.array([2., 4.])}
    meta = {"source_x_m": 0., "receiver_groups": [
        dict(label="test", component="uz", type="vertical_displacement", derivative_order=0, unit="m")
    ]}
    if missing == "source":
        arrays[prefix+"depth_m"] = np.full(2, 3.)
    if missing == "receiver":
        meta["source_depth_m"] = 1.
    if missing == "checksum_only":
        meta["array_sha256"] = {prefix+"depth_m": "0" * 64}
    np.savez(tmp_path / "simulation_records.npz", **arrays)
    (tmp_path / "simulation_settings.json").write_text(json.dumps(meta))
    if missing == "legacy":
        result = sr.export_waveforms(tmp_path, formats="csv")
        assert result["groups"][0]["depth_m"] == [0., 0.]
    else:
        for strict in (True, False):
            with pytest.raises(WaveformExportError, match="depth"):
                sr.export_waveforms(tmp_path, formats="csv", strict=strict)
        assert not list(tmp_path.rglob("*.csv"))

