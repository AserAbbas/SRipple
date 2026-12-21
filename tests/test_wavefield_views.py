"""Check physical grouping and displayed values against the original complex solution."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sripple import HalfSpace, SeabedProfile, Water
from sripple.notebook import wavefield as wf


@pytest.fixture
def data():
    soil = SeabedProfile((), HalfSpace(200., 400., 1800., .0125, .0125), Water(10.))
    offsets = np.array([1., 5., 15.])
    freq = np.array([10., 20.])
    with wf.Loading("test", enabled=False) as bar:
        results, issues = wf.decompose(freq, soil, offsets, "inclined", progress=bar, show_tables=False)
    assert not issues
    return soil, offsets, freq, results


def test_notebook_uses_display_choice_only():
    file = Path(__file__).resolve().parents[1] / "examples/wavefield_decomposition.ipynb"
    cells = json.loads(file.read_text("utf8"))["cells"]
    visible = "".join("".join(c["source"]) for c in cells
                      if not c["metadata"].get("jupyter", {}).get("source_hidden"))
    assert "CONTOUR =" not in visible
    assert 'BODY_WAVES = "separate"' in visible
    assert 'REMOVAL_VIEW = "receiver"' in visible
    assert "SHOW_DETAILS = False" in visible


@pytest.mark.parametrize("group", ["separate", "combined"])
def test_optional_row_keeps_both_amplitude_curves(data, group):
    _, offsets, freq, results = data
    args = (20, 5, freq, offsets, results)
    compact = wf.explore(*args, body_waves=group, show_tables=False)
    full = wf.explore(*args, body_waves=group, show_tables=False, show_details=True)
    try:
        assert len(compact.axes) == 2 and len(full.axes) == 4
        for key, ax in zip("abcd", full.axes):
            assert ax.get_title(loc="left").startswith(f"({key})")
        assert compact.axes[0].get_xlabel() == "Distance from source (m)"
        assert compact.axes[1].get_xlabel() == "Frequency (Hz)"
        for a, b in zip(compact.axes, full.axes[:2]):
            assert a.get_title(loc="left") == b.get_title(loc="left")
            assert len(a.lines) == len(b.lines) > 0
            for first, second in zip(a.lines, b.lines):
                assert first.get_label() == second.get_label()
                np.testing.assert_array_equal(first.get_xydata(), second.get_xydata())
    finally:
        plt.close(compact)
        plt.close(full)


def test_details_requires_boolean(data):
    _, offsets, freq, results = data
    with pytest.raises(ValueError, match="SHOW_DETAILS"):
        wf.explore(20, 5, freq, offsets, results, show_details="False")


def test_coherent_sum_preserves_other_poles_and_total(data):
    _, _, _, results = data
    row = results[20.]
    parts = wf.components(row, "combined")
    assert set(parts) == {"Scholte", "P + SV", "Other poles"}
    np.testing.assert_array_equal(parts["P + SV"], row.p[0] + row.sv[0])
    np.testing.assert_array_equal(parts["Other poles"], row.additional_poles[0])
    np.testing.assert_allclose(sum(parts.values()), row.reconstructed[0], atol=0, rtol=1e-12)
    assert np.any(abs(parts["P + SV"]) < .99 * (abs(row.p[0]) + abs(row.sv[0])))
    with pytest.raises(ValueError, match="BODY_WAVES"):
        wf.components(row, "elastic")


@pytest.mark.parametrize("group", ["separate", "combined"])
def test_labels_and_amplitudes_at_selected_receiver(data, group):
    _, offsets, freq, results = data
    row = results[20.]
    z = row.reconstructed[0, 1]
    old = row.total.copy()
    parts = wf.components(row, group)
    fig = wf.explore(20, 5, freq, offsets, results, detail="projection",
                     body_waves=group, show_details=True, show_tables=False)
    try:
        signed = [p.get_width() for p in fig.axes[3].patches]
        bars = [p.get_width() for p in fig.axes[2].patches]
        np.testing.assert_allclose(signed, [100*(v[1]/z).real for v in parts.values()])
        np.testing.assert_allclose(bars, [abs(z)*1e9]+[abs(z-v[1])*1e9 for v in parts.values()])
        np.testing.assert_array_equal(row.total, old)
        for i in (0, 1):
            line = next(k for k in fig.axes[i].lines if k.get_label() == "Direct")
            assert line.get_ydata()[1] == pytest.approx(abs(old[0, 1])*1e9)
    finally:
        plt.close(fig)


def test_failed_receiver_has_no_bars_and_keeps_frequency_gap(data):
    _, offsets, freq, results = data
    results[20.].receiver_accepted[0, 1] = False
    fig = wf.explore(20, 5, freq, offsets, results, body_waves="combined", show_details=True, show_tables=False)
    try:
        assert not fig.axes[3].patches and not fig.axes[2].patches
        line = next(l for l in fig.axes[1].lines if l.get_label() == "P + SV")
        assert np.isnan(line.get_ydata()[1])
    finally:
        plt.close(fig)


def test_csv_grouping_matches_plots(data, tmp_path):
    soil, offsets, freq, results = data
    path = tmp_path / "combined.csv"
    wf.export_csv(path, freq, results, "inclined", soil, {}, offsets, body_waves="combined")
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    assert all(r["term"] not in ("P", "SV") for r in rows)
    grouped = [r for r in rows if r["term"] == "P + SV"]
    assert len(grouped) == len(freq)*len(offsets)
    for r in grouped:
        o = results[float(r["Hz"])]
        j = list(offsets).index(float(r["offset_m"]))
        assert complex(float(r["real_m_per_N"]), float(r["imag_m_per_N"])) == o.p[0, j] + o.sv[0, j]
        assert r["contour"] == "inclined"


def test_original_distance_view_remains_available(data):
    _, offsets, freq, results = data
    fig = wf.explore(20, 5, freq, offsets, results, removal_view="distance",
                     body_waves="combined", show_details=True, show_tables=False)
    try:
        line = next(l for l in fig.axes[2].lines if l.get_label() == "Omit P + SV")
        row = results[20.]
        expected = wf.omission(row.reconstructed[0], row.p[0]+row.sv[0], row.receiver_accepted[0])
        np.testing.assert_array_equal(line.get_ydata(), expected)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("water", [None, Water(10.)])
def test_source_legend_clear_before_display(water, monkeypatch):
    from sripple.notebook import steps
    soil = SeabedProfile((), HalfSpace(200., 400., 1800., .0125, .0125), water)
    group = dict(type="vertical_displacement", x_m=np.arange(1., 48., 2.))
    shown = []

    def inspect():
        ax = plt.gcf().axes[0]
        ax.figure.canvas.draw()
        assert "1–47 m" in ax.get_title() and "2 m spacing" in ax.get_title()
        assert not ax.title.get_window_extent().overlaps(ax.get_legend().get_window_extent())
        shown.append(True)

    monkeypatch.setattr(steps.plt, "show", inspect)
    _, fig = steps.decomposition_geometry(soil, [group], 0., "vertical", 0.)
    plt.close(fig)
    assert shown

