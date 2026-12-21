# SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path

import numpy as np
import pytest

from sripple import cli
from sripple.notebook import wavefield


def test_decomposition_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "find_spec", lambda name: object() if name == "jupyterlab" else None)
    calls = []
    monkeypatch.setattr(
        cli.subprocess, "call", lambda cmd, cwd: calls.append((cmd, cwd)) or 0
    )
    for suffix in ("", "_2"):
        assert (
            cli.main(["notebook", "decomposition", "--directory", str(tmp_path)]) == 0
        )
        name = "wavefield_decomposition" + suffix + ".ipynb"
        assert calls[-1][0][-1] == name and calls[-1][1] == tmp_path.resolve()
        assert (tmp_path / name).read_bytes() == (
            Path(__file__).resolve().parents[1]
            / "examples/wavefield_decomposition.ipynb"
        ).read_bytes()
    with pytest.raises(SystemExit):
        cli.main(["notebook", "unknown", "--directory", str(tmp_path)])


@pytest.mark.parametrize(
    "contour,damping", [("inclined", 1.25), ("vertical", 1.25), ("elastic", 0.0)]
)
def test_decomposition_terms(contour, damping, tmp_path):
    model, _, _ = wavefield.make_model(
        [(None, 200.0, 400.0, 1800.0, damping, damping)], contour, "hysteretic", 20.0
    )
    offset = np.array([1.0, 5.0, 15.0])
    freq = np.array([20.0])
    with wavefield.Loading("Test", enabled=False) as progress:
        results, issues = wavefield.decompose(
            freq, model, offset, contour, progress=progress, show_tables=False
        )
        result = results[20.0]
        assert not issues and result.receiver_accepted.all()
        parts = wavefield.components(result)
        assert ("Body integrals" in parts) == (contour == "elastic")
        np.testing.assert_allclose(sum(parts.values()), result.total[0], rtol=2.0e-4)
        wavefield.export_csv(
            tmp_path / "wave.csv", freq, results, contour, model, issues, offset
        )
        assert "Direct" in (tmp_path / "wave.csv").read_text(encoding="utf8")


def test_decomposition_model_checks():
    for rows in (
        [],
        [(1.0, 200, 400, 1800, 1.0, 1.0)],
        [(None, True, 400, 1800, 1.0, 1.0)],
    ):
        with pytest.raises(ValueError):
            wavefield.make_model(rows, "inclined", "hysteretic", 20.0)
