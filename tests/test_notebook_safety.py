# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression checks for notebook export integrity, modal plots and mixed sensor groups."""

from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pytest
import sripple as sr
from sripple.notebook import helpers as ui
from sripple.notebook import simulation as sim


@pytest.fixture(scope="module")
def survey():
    profile = sr.SeabedProfile.from_arrays(
        [], [200.0], [400.0], [1800.0], water_depth=10.0, dp=[0.0], ds=[0.0]
    )
    groups = [
        {"type": "vertical_displacement", "x_m": [20.0, 22.0, 24.0], "depth_m": 1.0},
        {"type": "pressure", "x_m": [20.0, 22.0, 24.0], "depth_m": -1.0},
    ]
    return profile, groups, sr.prepare_source("sinusoid", frequency=8.0)


@pytest.fixture(scope="module")
def run(survey):
    return sim.run_simulation(*survey)


@pytest.mark.parametrize(
    "edit", ["sample", "nan", "width", "source", "time", "unit", "position", "group"]
)
def test_native_rejects_damage_before_writing(run, tmp_path, edit):
    trial = deepcopy(run)
    first = trial["groups"][0]
    if edit == "sample":
        first["traces"][0, 0] += 1.0
    elif edit == "nan":
        first["traces"][0, 0] = np.nan
    elif edit == "width":
        first["traces"] = first["traces"][:50, :2]
    elif edit == "source":
        trial["source_direction"] = "radial"
    elif edit == "time":
        trial["source"].metadata["sample_interval_s"] *= 2
    elif edit == "unit":
        first["unit"] = "Pa"
    elif edit == "position":
        first["x_m"] = first["x_m"][::-1]
    else:
        trial["groups"].pop()
    with pytest.raises(ValueError):
        sim.export_simulation(trial, tmp_path)
    assert not list(tmp_path.iterdir())


def test_source_metadata_owned_by_run(survey, tmp_path):
    profile, groups, initial = survey
    source = deepcopy(initial)
    result = sim.run_simulation(profile, groups, source)
    source.metadata["sample_interval_s"] *= 2
    saved = sim.export_simulation(result, tmp_path)
    assert saved["source"]["sample_interval_s"] == initial.dt
    with np.load(tmp_path / "simulation_records.npz", allow_pickle=False) as archive:
        np.testing.assert_allclose(np.diff(archive["time_s"]), initial.dt)


def test_mixed_progress_and_cache(survey, run):
    profile, groups, source = survey
    cache = sim.ResponseCache()
    for domain, pair in enumerate(groups):
        one = sim.run_simulation(profile, [pair], source)
        np.testing.assert_array_equal(run["groups"][domain]["traces"], one["groups"][0]["traces"])
    for cached in (False, True):
        events = []
        trial = sim.run_simulation(*survey, cache=cache, progress=events.append)
        phases = [e["phase"] for e in events]
        assert phases.count("calculation_started") == phases.count("calculation_finished") == 1
        assert phases[0] == "calculation_started" and phases[-1] == "calculation_finished"
        finished = [e for e in events if e["phase"] == "synthetic_frequency_finished"]
        assert [(e["domain_index"], e["frequency"], e["reused"]) for e in finished] == [
            (0, 8.0, cached),
            (1, 8.0, cached),
        ]
        assert trial["solved_frequencies"] == int(not cached)
        assert trial["reused_frequencies"] == int(cached)
        assert trial["solved_integrations"] == 2 * int(not cached)
        assert trial["reused_integrations"] == 2 * int(cached)


def test_mixed_partial_cache_and_interruption(survey):
    profile, groups, source = survey
    cache = sim.ResponseCache()
    sim.run_simulation(profile, groups[:1], source, cache=cache)
    trial = sim.run_simulation(*survey, cache=cache)
    assert (trial["solved_frequencies"], trial["reused_frequencies"]) == (1, 0)
    assert (trial["solved_integrations"], trial["reused_integrations"]) == (1, 1)
    phases = []

    def interrupt(event):
        phases.append(event["phase"])
        if phases[-1] == "synthetic_frequency_started":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        sim.run_simulation(*survey, cache=cache, progress=interrupt)
    assert "calculation_finished" not in phases


def test_cached_reference_restored_after_edit():
    p = sr.SeabedProfile.from_arrays(
        [10.0], [160, 400], [800, 1000], [1750, 1900], dp=[0.012] * 2, ds=[0.02] * 2
    )
    f = [20.0, 30.0]
    cache = sr.ElasticReferenceCache()
    ref = cache.get_or_build(p, f, None)
    baseline = sr.compute_modes(p, f, reference=ref, strict=True)
    # A user keeping just higher modes must not alter a later independent solve.
    w, a, b, j, q = ref.selections[0]
    ref.selections[0] = (w[1:], a[:, 1:], b[:, 1:], j, q[1:])
    recovered = cache.get_or_build(p, f, None)
    assert recovered is not ref
    np.testing.assert_array_equal(
        sr.compute_modes(p, f, reference=recovered, strict=True).velocity, baseline.velocity
    )
    recovered.selections[0][0][:] *= 0.5
    assert cache.get_or_build(p, f, None) is not recovered
    assert cache.stats()["entries"] == 1


def test_overlay_follows_physical_branch_after_rank_exchange():
    profile = sr.SeabedProfile.from_arrays(
        [10.0], [200, 800], [400, 1600], [1800, 1800], dp=[0.025, 0.0063], ds=[0.025, 0.0063]
    )
    f = np.array([24.0, 24.5])
    modal = sr.track_branches(ui.run_modes(profile, f))
    ids = modal.diagnostics["branch_tracking"]["branch_id"]
    assert ids[0, 3] == ids[1, 4] != ids[1, 3]
    r = np.arange(1.0, 22.0)
    group = sim.receiver_groups(profile, [{"type": "vertical_displacement", "x_m": r}])[0]
    group["spectra"] = np.exp(2j * np.pi * f[:, None] * r / 200.0)
    actual, data = sim.plot_dispersion(group, f, modal=modal, velocity_max=800)
    plain, baseline = sim.plot_dispersion(group, f, velocity_max=800)
    try:
        lines = actual.axes[0].lines[1:-1]
        curves = list(sr.branch_curves(modal))
        assert len(lines) == len(curves)
        for line, (_, hz, speed, _, _) in zip(lines, curves):
            np.testing.assert_array_equal(line.get_xdata(), hz)
            np.testing.assert_array_equal(line.get_ydata(), speed)
        for name in ("power", "picks_m_s", "pick_usable"):
            np.testing.assert_array_equal(data[name], baseline[name])
        with pytest.raises(ValueError, match="frequencies"):
            ui.dispersion_image(group["spectra"], r, f[::-1], data["velocity_m_s"], modal)
        with pytest.raises(ValueError, match="finite"):
            ui.check_acquisition(f, [1.0, 2.0, np.nan], modal, peak_hz=5.0, delay_s=0.0)
    finally:
        plt.close(actual)
        plt.close(plain)


def test_summary_uses_original_rank(survey):
    modal = sr.ModalResult(
        np.array([20.0]),
        np.array([[220.0, 210.0]]),
        {"uz": np.array([[1.0, 2.0]])},
        survey[0],
        attenuation=np.array([[0.1, 0.2]]),
    )
    modal.run_metadata = {"notebook": {"accuracy_checks": False}}
    row = ui.modal_summary(modal.sorted_by_velocity(), allow_unchecked=True)[0]
    assert row[2:5] == ["M1", "210.00", "0.2"]


@pytest.mark.parametrize("bad", [True, np.bool_(True), np.complex128(100 + 1j), np.array([100.0])])
def test_bad_controls(run, bad):
    group = run["groups"][0]
    for kwargs in [{"max_traces": bad}, {"time_limits": [0, bad]}]:
        with pytest.raises(ValueError):
            sim.plot_waterfall(group, **kwargs)
    for key in ("velocity_min", "velocity_max", "velocity_step", "min_aperture_wavelengths"):
        with pytest.raises(ValueError):
            sim.plot_dispersion(group, [8.0], **{key: bad})
    with pytest.raises(ValueError):
        sim.ResponseCache(bad)


def test_bounded_grid_and_zero_row_policy():
    with pytest.raises(ValueError):
        sim.ResponseCache(33.9)
    np.testing.assert_array_equal(ui._velocity_grid(80, 179.99, 5), np.arange(80.0, 180.0, 5))
    with pytest.raises(ValueError):
        ui._velocity_grid(80, 90, 50)
    zero = np.zeros((2, 3), complex)
    other = zero.copy()
    other[1] = 1
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(ui.compare_spectra(other, zero), [0.0, np.inf])
