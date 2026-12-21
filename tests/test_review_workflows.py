"""Regression cases from the two-pass waveform review."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import sripple as sr
from sripple.notebook import simulation as sim


def wet():
    return sr.SeabedProfile((), sr.HalfSpace(500., 1600., 1800., .02, .02), sr.Water(10.))


@pytest.mark.parametrize("component,frequency", [
    ("p", 10.036952644629773), ("uz", 18.372833390262965), ("exx", 13.742189736682759),
])
def test_a_single_small_tail_increment_is_insufficient(component, frequency):
    p = wet()
    result, info = sr.synthetic_sensor_records(
        p, [frequency], [5.], components=component, return_info=True, rtol=1e-7,
    )
    reference = sr.synthetic_sensor_records(
        p, [frequency], [5., 10.], components=component, integration="contour", rtol=1e-9,
    )
    history = info[0]["convergence_drivers"]["tail_range"]
    assert len(history) >= 2
    assert max(item["relative_change"] for item in history[-2:]) < 1e-7
    np.testing.assert_allclose(result[component], reference[component][:, :1], rtol=1e-7)


@pytest.mark.parametrize("loss", [.001, .01, .02, .05])
def test_increasing_real_grid_budget_does_not_break_auto(loss):
    p = sr.SeabedProfile((), sr.HalfSpace(250., 800., 1800.))
    kw = {"components": ("uz", "ux"), "damping": loss}
    args = p, [20.], [20., 40.]
    ref = sr.synthetic_sensor_records(*args, integration="contour", rtol=1e-8, **kw)
    for ratio in (.99, 1., 1.25, 2., 4.):
        budget = round(ratio*120/loss)
        data, diag = sr.synthetic_sensor_records(*args, max_samples=budget, return_info=True, **kw)
        assert diag[0]["n_k"] <= budget
        for c in ref:
            np.testing.assert_allclose(data[c], ref[c], rtol=2e-4)


def test_long_marine_array_high_frequency():
    profile = sr.SeabedProfile((), sr.HalfSpace(75., 1600., 1800., .02, .02), sr.Water(30.))
    args = profile, [75., 100.], [1., 10., 40., 80.]
    parts = ("uz", "ux", "p")
    values, info = sr.synthetic_sensor_records(*args, components=parts, return_info=True)
    expected = sr.synthetic_sensor_records(*args, components=parts, integration="contour", rtol=1e-8)
    assert all(d["n_k"] <= 2_000_000 and d["range_converged"] for d in info)
    for c in parts:
        np.testing.assert_allclose(values[c], expected[c], rtol=1e-4)


def test_one_frequency_event_pair_per_requested_row():
    events = []
    p = sr.SeabedProfile((), sr.HalfSpace(250., 1600., 1800., .02, .02), sr.Water(10.))
    sr.synthetic_sensor_records(
        p, [10., 20., 10.], [.2, 20., 40.], components="uz",
        control=sr.RunControl(progress=events.append),
    )
    observed = [(e["phase"], e["index"], e["count"]) for e in events
                if e["phase"].startswith("synthetic_frequency_")]
    assert observed == [(f"synthetic_frequency_{step}", i, 3) for i in range(3)
                        for step in ("started", "finished")]


@pytest.mark.parametrize("invalid", [[True, 2], np.array([2+30j, 3+5j])])
def test_bad_coordinates_are_not_changed(invalid):
    for solver in (sr.synthetic_sensor_records, sr.synthetic_vertical_records):
        for f, r in (([10.], invalid), (invalid, [10.])):
            with pytest.raises(ValueError, match="real numbers"):
                solver(wet(), f, r)
    for key in ("x_m", "depth_m"):
        group = {"type": "vertical_displacement", "x_m": [1., 2.], key: invalid}
        with pytest.raises(ValueError, match="real numbers"):
            sim.receiver_groups(wet(), [group])


def test_two_depths_at_common_horizontal_positions():
    p = sr.SeabedProfile(
        tuple(sr.Layer(h, 250., 1500., 1800., .02, .02) for h in (.2, .5, 3.)),
        wet().halfspace, sr.Water(30.),
    )
    groups = [
        {"label": "Seabed", "type": "vertical_displacement", "x_m": [2., 4.]},
        {"label": "Hydrophones", "type": "pressure", "x_m": [2., 4.], "depth_m": -15.},
    ]
    fig = sim.plot_geometry(p, groups)
    ax = fig.axes[0]
    markers = {line.get_label(): line.get_marker() for line in ax.lines}
    assert markers["Hydrophones"] != markers["Seabed"]
    assert not any(t.get_text() in ("Layer 1", "Layer 2") for t in ax.texts)
    plt.close(fig)


def test_sparse_dispersion_display_preserves_gaps():
    f = np.array([5., 7., 35., 37.])
    offsets = np.arange(2., 26., 2.)
    spectra = np.exp(2j*np.pi*f[:, None]*offsets/200.)
    group = {"label": "Test", "offset_m": offsets, "spectra": spectra,
             "time_s": np.arange(200)*.005}
    fig, data = sim.plot_dispersion(group, f, velocity_min=160., velocity_max=260.)
    mesh = fig.axes[0].collections[0]
    edges = mesh.get_coordinates()[0, :, 0]
    mask = np.ma.getmaskarray(mesh.get_array()).reshape(-1, len(edges)-1)
    assert mask[:, np.searchsorted(edges, 20.)-1].all()
    assert not mask[:, np.searchsorted(edges, 7.)-1].any()
    np.testing.assert_array_equal(data["frequency_hz"], f)
    np.testing.assert_allclose(data["raw_picks_m_s"], 200.)
    plt.close(fig)

