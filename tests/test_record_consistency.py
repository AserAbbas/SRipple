# SPDX-License-Identifier: GPL-3.0-or-later
"""Check the observable, not just successful execution."""

import json
from dataclasses import replace

import numpy as np
import pytest

import sripple as sr
from sripple.notebook import simulation
from sripple import decomposition as d


@pytest.mark.parametrize("path", ["inclined", "vertical"])
def test_two_thin_layers_at_long_wavelength(path):
    # Same model as verification/thin_layer_reference.py. Check both paths
    # against an independent state-space calculation at the hardest point.
    from _state_space_reference import _state
    from scipy.linalg import expm, schur

    model = sr.SeabedProfile(
        (
            sr.Layer(0.05, 150, 450, 1700, 0.02, 0.02),
            sr.Layer(0.05, 260, 730, 1800, 0.02, 0.02),
        ),
        sr.HalfSpace(400, 1000, 1900, 0.02, 0.02),
    )
    w = 2 * np.pi * 0.05
    for k in (1 + 1j, 10 + 10j, 10 + 0j):
        h = model.halfspace
        scale = h.density * h.vs**2 * abs(k)
        _, modes, count = schur(
            _state(h, k, w, scale, 0.0), output="complex", sort="lhp"
        )
        assert count == 2
        X = modes[:, :2]
        for layer in reversed(model.layers):
            X = expm(-layer.thickness * _state(layer, k, w, scale, 0.0)) @ X
            X = np.linalg.qr(X)[0]
        ref = X[:2] @ np.linalg.solve(X[2:], np.array([0.0, -1.0]) / scale)
        np.testing.assert_allclose(
            d._response(model, w, np.array([k]), 0.0), ref[1], rtol=1e-8, atol=0
        )
    r = [1.0, 5.0, 20.0]
    f = [0.05, 0.2, 1.0]
    result = sr.decompose_wavefield(model, f, r, contour=path)
    assert result.receiver_accepted.all()
    u = sr.synthetic_sensor_records(model, f, r, rtol=1.0e-6)["uz"]
    np.testing.assert_allclose(result.total, u, rtol=1.0e-6, atol=0)
    np.testing.assert_allclose(result.reconstructed, u, rtol=1.0e-5, atol=0)


def test_decimal_fourier_bin_at_limit():
    args = dict(record_duration=5.04, sample_interval=0.0048, frequency=25.0)
    s = sr.prepare_source("sinusoid", max_frequency=25.0, **args)
    np.testing.assert_allclose(s.active_frequencies, [25.0])
    with pytest.raises(ValueError, match="energy"):
        sr.prepare_source("sinusoid", max_frequency=24.999, **args)


@pytest.mark.parametrize("dtype", [np.int16, np.float16, np.float32])
@pytest.mark.parametrize("side", [0, 512])
def test_normalize_recorded_source_before_scaling(dtype, side):
    def source(t):
        a = np.zeros_like(t, dtype=dtype)
        a[45:51] = [-32768] * 3 + [side] * 3
        return a

    with pytest.warns(UserWarning, match="frequency range"):
        s = sr.prepare_source("custom", custom=source, peak_force=100000.0)
    assert max(abs(s.requested_force)) == pytest.approx(100000.0)
    assert max(abs(s.force)) == pytest.approx(100000.0)


@pytest.mark.parametrize("v", [[120.0, 180.0, 300.0], [300.0, 180.0, 120.0]])
def test_separated_aliases_are_not_unique_picks(v):
    r = 2.0 * np.arange(1, 25)
    u = np.exp(2j * np.pi * 100 * r / 300)
    P = sr.fdbf_power(u[None, :], r, [100.0], v)
    assert np.isnan(sr.pick_maximum(P, v)[0])
    with pytest.raises(ValueError, match="min_receivers"):
        sr.fdbf_power(u[None, :], r, [100.0], v, min_receivers=2.5)


def test_damped_archive_and_replacement(tmp_path, monkeypatch):
    m = sr.SeabedProfile((), sr.HalfSpace(200, 400, 1800, 0.02, 0.02))
    a = sr.compute_modes(m, [20.0])
    dest = tmp_path / "run.npz"
    a.save(dest)
    original = dest.read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        sr.save_result(a, dest, overwrite="False")
    with pytest.raises(ValueError, match="attenuation"):
        sr.save_result(replace(a, attenuation=None), dest, overwrite=True)
    with np.load(dest, allow_pickle=False) as z:
        vals = dict(z)
    manifest = json.loads(vals["manifest"].item())
    manifest["content"]["attenuation"] = None
    vals["manifest"] = np.array(json.dumps(manifest))
    np.savez(tmp_path / "broken.npz", **vals)
    with pytest.raises(ValueError, match="attenuation"):
        sr.load_result(tmp_path / "broken.npz")

    def fail(*args, **kwargs):
        raise OSError("write failure")

    monkeypatch.setattr(np, "savez_compressed", fail)
    with pytest.raises(OSError, match="write failure"):
        sr.save_result(a, dest, overwrite=True)
    assert dest.read_bytes() == original


def test_resolved_high_loss_round_trip(tmp_path):
    m = sr.SeabedProfile(
        (),
        sr.HalfSpace(275, 550, 1800, 0.1, 0.1),
        damping_model="kelvin_voigt",
        reference_frequency_hz=10,
    )
    with pytest.warns(RuntimeWarning, match="Kelvin"):
        resolved = m.at_frequency(60.0)
    a = sr.compute_modes(resolved, [60.0])
    dest = tmp_path / "resolved.npz"
    a.save(dest)
    b = sr.load_result(dest)
    assert b.profile == a.profile
    np.testing.assert_array_equal(a.complex_wavenumber, b.complex_wavenumber)


@pytest.mark.parametrize("damage", ["source", "dtype", "shape", "seal", "none"])
def test_native_record_pair_integrity(tmp_path, damage):
    m = sr.SeabedProfile((), sr.HalfSpace(200, 400, 1800, 0.02, 0.02))
    run = simulation.run_simulation(
        m,
        [{"type": "vertical_displacement", "x_m": [2.0, 5.0, 10.0]}],
        sr.prepare_source("sinusoid", frequency=8.0),
    )
    simulation.export_simulation(run, tmp_path)
    settings = tmp_path / "simulation_settings.json"
    path = tmp_path / "simulation_records.npz"
    if damage == "none":
        assert len(sr.export_waveforms(tmp_path, formats="csv")["files"]) == 1
        return
    if damage == "source":
        meta = json.loads(settings.read_text())
        meta["source_depth_m"] = 3.0
        settings.write_text(json.dumps(meta))
    else:
        with np.load(path) as z:
            vals = dict(z)
        x = vals["group_0_traces"]
        if damage == "seal":
            vals.pop("sripple_run_sha256")
        elif damage == "dtype":
            vals["group_0_traces"] = x.view(np.int64)
        else:
            vals["group_0_traces"] = x.reshape(200, 6)
        np.savez(path, **vals)
    with pytest.raises(sr.WaveformExportError, match="Checksum"):
        sr.export_waveforms(tmp_path, formats="csv")
    assert not list(tmp_path.rglob("*.csv"))
