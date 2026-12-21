# SPDX-License-Identifier: GPL-3.0-or-later
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest

from sripple import cli


def test_launch_in_current_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "find_spec", lambda name: object() if name == "jupyterlab" else None)
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(cli.subprocess, "call", lambda cmd, cwd: calls.append((cmd, cwd)) or 0)
    assert cli.main(["notebook"]) == 0
    assert calls == [([sys.executable, "-m", "jupyterlab", "synthetic_simulation.ipynb"], tmp_path.resolve())]
    assert (tmp_path / "synthetic_simulation.ipynb").read_bytes() == cli._source().read_bytes()


def test_never_overwrite(tmp_path, monkeypatch):
    folder = tmp_path / "New field study"
    folder.mkdir()
    old = folder / "synthetic_simulation.ipynb"
    old.write_bytes(b"my research")
    monkeypatch.setattr(cli, "find_spec", lambda name: None)
    for number in (2, 3):
        assert cli.main(["notebook", "--copy-only", "--directory", str(folder)]) == 0
        assert (folder / f"synthetic_simulation_{number}.ipynb").read_bytes() == cli._source().read_bytes()
    assert old.read_bytes() == b"my research"


def test_helpful_errors(monkeypatch, tmp_path, capsys):
    def fails(match, *args):
        with pytest.raises(SystemExit) as info:
            cli.main(["notebook", "--directory", str(tmp_path), *args])
        assert info.value.code == 2
        assert match in capsys.readouterr().err
    fails("existing folder", "--copy-only", "--directory", str(tmp_path / "missing"))
    monkeypatch.setattr(cli, "find_spec", lambda name: None)
    fails("JupyterLab is missing")
    monkeypatch.setattr(cli, "_source", lambda example: tmp_path / "missing")
    fails("writable folder", "--copy-only")
    monkeypatch.setattr(cli, "_source", lambda example: None)
    fails("Bundled notebook missing", "--copy-only")
    assert not list(tmp_path.iterdir())


def test_installed_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "site-packages/sripple/cli.py"))
    class Entry(PurePosixPath):
        def locate(self):
            return tmp_path / "installed.ipynb"
    manifest = SimpleNamespace(version=cli.__version__, files=[Entry("other"), Entry("../../share/sripple/examples/synthetic_simulation.ipynb")])
    monkeypatch.setattr(cli, "distribution", lambda name: manifest)
    assert cli._source() is None
    example = Path(tmp_path, "installed.ipynb")
    example.touch()
    assert cli._source() == example
    manifest.version = "0.0.0"
    assert cli._source() is None

