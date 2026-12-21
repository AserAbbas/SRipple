# SPDX-License-Identifier: GPL-3.0-or-later
"""Decomposition plot selections, numerical gaps and export recovery."""

import csv

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sripple.notebook import wavefield as wf


@pytest.mark.parametrize(
    "row", [np.array(3), (None, np.complex128(200 + 2j), 400, 1800, 1, 1)]
)
def test_malformed_soil_stops_before_calculation(row):
    with pytest.raises(ValueError, match="six values|real numbers"):
        wf.make_model([row], "inclined", "hysteretic", 20)


@pytest.fixture
def survey():
    model, _, _ = wf.make_model(
        [(None, 200, 400, 1800, 1.25, 1.25)], "inclined", "hysteretic", 20
    )
    offset = np.array([1.0, 5.0, 9.0])
    freq = np.array([10.0, 20.0, 30.0])
    with wf.Loading("Test", enabled=False) as bar:
        results, _ = wf.decompose(
            freq, model, offset, "inclined", progress=bar, show_tables=False
        )
        yield model, offset, freq, results, bar


def test_rejected_frequency_is_a_gap_and_display_preserves_solution(
    survey, monkeypatch
):
    _, offset, freq, results, _ = survey
    before = results[20.0].total.copy()
    monkeypatch.setattr(wf.plt, "show", lambda: None)
    for detail, scale in [("projection", "log"), ("modes", "linear")]:
        fig = wf.explore(
            20, 5, freq, offset, results, detail=detail, scale=scale,
            show_details=True, show_tables=False,
        )
        try:
            assert fig.axes[0].get_yscale() == scale
            assert "20 Hz" in fig.axes[0].get_title(loc="left")
            if detail == "modes":
                assert fig.axes[3].get_legend() is not None
        finally:
            plt.close(fig)
    np.testing.assert_array_equal(before, results[20.0].total)
    del results[20.0]
    fig = wf.explore(10, 5, freq, offset, results, show_tables=False)
    try:
        direct = next(
            line for line in fig.axes[1].lines if line.get_label() == "Direct"
        )
        np.testing.assert_array_equal(
            np.isnan(direct.get_ydata()), [False, True, False]
        )
    finally:
        plt.close(fig)


def test_partial_export_never_claims_success(survey, tmp_path, monkeypatch):
    model, offset, freq, results, bar = survey
    args = (
        tmp_path,
        None,
        None,
        object(),
        freq,
        results,
        "inclined",
        model,
        {},
        offset,
        bar,
    )
    for invalid in ["bad?.csv", "con.csv", "NUL.extra.csv", "../test.csv", "a\nb.csv"]:
        with pytest.raises(ValueError, match="CSV_NAME"):
            wf.save(True, invalid, *args)
    assert not list(tmp_path.iterdir())

    def fail(folder):
        raise OSError("No space left")

    monkeypatch.setattr(wf.ui, "save_figure", lambda fig, folder, name: None)
    with pytest.raises(OSError, match="No space"):
        wf.save(True, "terms.csv", *args, save_settings=fail)
    failed = next(tmp_path.iterdir())
    assert (failed / "INCOMPLETE.txt").exists()
    folder = wf.save(True, "terms.csv", *args)
    assert folder != failed and not (folder / "INCOMPLETE.txt").exists()
    with (folder / "terms.csv").open(encoding="utf8") as stream:
        direct = [row for row in csv.DictReader(stream) if row["term"] == "Direct"]
    assert len(direct) == len(freq) * len(offset)
    expected = np.concatenate([results[f].total[0] for f in freq])
    np.testing.assert_array_equal(
        [
            complex(float(row["real_m_per_N"]), float(row["imag_m_per_N"]))
            for row in direct
        ],
        expected,
    )
