"""Check the actual editable inputs, including the four original test geometries."""
import ast
import json
import sys
import types
from importlib.machinery import PathFinder
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import pytest
from _notebook_bootstrap import _load_sripple

from sripple.notebook import session as guide
from sripple.notebook import steps

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _profile_inputs(source):
    """Read literal settings, including the notebook's dict(key=value) rows."""
    def value(node):
        if isinstance(node, ast.List):
            return [value(item) for item in node.elts]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
            assert not node.args and all(pair.arg for pair in node.keywords)
            return {pair.arg: ast.literal_eval(pair.value) for pair in node.keywords}
        return ast.literal_eval(node)

    settings = {}
    for stmt in ast.parse(source).body:
        assert isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
        name = stmt.targets[0]
        assert isinstance(name, ast.Name) and name.id not in settings
        settings[name.id] = value(stmt.value)
    return settings


def test_profile_input_reader_rejects_calls():
    with pytest.raises(ValueError):
        _profile_inputs("LAYERS = [dict(vs=compute_velocity())]")


def _run_profile_cell(cells, ns, inputs):
    # Verify the actual notebook wiring as well as its displayed values.
    cell = next(s for s in cells if "state.start('profile'" in s)
    start, assignment, finish = ast.parse(cell).body
    assert ast.unparse(start.value) == "state.start('profile', globals())"
    call = assignment.value
    assert ast.unparse(call.func) == "steps.simulation_profile"
    assert [item.id for item in assignment.targets[0].elts] == ["profile", "profile_figure"]
    assert [arg.id for arg in call.args] == [*inputs, "SHOW_DENSITY_PANEL"]
    assert not call.keywords and ast.unparse(finish.value.func) == "state.finish"
    assert [ast.unparse(arg) for arg in finish.value.args[:2]] == ["'profile'", "globals()"]
    tracked = ast.literal_eval(finish.value.args[2])
    assert tracked.split() == list(inputs)
    ns["state"].start("profile", ns)
    ns["profile"], ns["profile_figure"] = steps.simulation_profile(*(ns[arg.id] for arg in call.args))
    ns["state"].finish("profile", ns, tracked)


@pytest.mark.parametrize("case,vs,water", [
    ("submerged", [250, 130, 350], 10.),
    ("land", [250, 130, 350], None),
    ("halfspace", [200], None),
    ("one_layer", [200, 400], None),
    ("edited", [270, 130, 350], 4.),
])
def test_model_from_visible_rows(case, vs, water, tmp_path):
    book = json.loads((EXAMPLES/"synthetic_simulation.ipynb").read_text(encoding="utf8"))
    cells = ["".join(c["source"]) for c in book["cells"]]
    inputs = _profile_inputs(next(s for s in cells if s.startswith("# USER PROFILE INPUTS")))
    ns = {**inputs, "state": guide.Session("profile run"), "SHOW_DENSITY_PANEL": True}
    if case != "submerged":
        ns["WATER_DEPTH_M"] = water
    if case == "edited":
        ns["LAYERS"][0]["vs"] = vs[0]
    if case in ("halfspace", "one_layer"):
        soft = {"vs": 200., "vp": 400., "density": 1800., "dp": .02, "ds": .02}
        stiff = {"vs": 400., "vp": 800., "density": 2000., "dp": .02, "ds": .02}
        ns["LAYERS"] = [] if case == "halfspace" else [dict(thickness=10., **soft)]
        ns["HALFSPACE"] = soft if case == "halfspace" else stiff
    _run_profile_cell(cells, ns, inputs)
    plt.close(ns["profile_figure"])
    model = ns["profile"]
    assert [m.vs for m in (*model.layers, model.halfspace)] == vs
    assert (model.water.depth if model.water else None) == water
    assert model.min_damping(0.) > 0.
    ns["state"].record(tmp_path, ns)
    saved = json.loads((tmp_path/"notebook_settings.json").read_text(encoding="utf8"))["settings"]
    for key in ("LAYERS", "HALFSPACE", "WATER_DEPTH_M"):
        assert saved[key] == ns[key]
    ns["HALFSPACE"]["vs"] += 5.
    with pytest.raises(RuntimeError, match="HALFSPACE"):
        ns["state"].start("run", ns)


def test_packaged_examples_and_no_path_injection():
    names = {"synthetic_simulation.ipynb", "wavefield_decomposition.ipynb"}
    assert {p.name for p in EXAMPLES.iterdir() if p.is_file()} == names
    for name in names:
        source = (EXAMPLES / name).read_text(encoding="utf8")
        assert "from sripple.notebook import" in source and "sys.path" not in source
        assert "PROFILE_NAME" not in source


@pytest.mark.parametrize("example", ["synthetic_simulation.ipynb", "wavefield_decomposition.ipynb"])
def test_notebook_loader_matches_reference(example):
    """Reject unexpected notebook code before testing the loader in-process."""
    book = json.loads((EXAMPLES / example).read_text(encoding="utf8"))
    source = next("".join(c["source"]) for c in book["cells"]
                  if "def _load_sripple(" in "".join(c["source"]))
    prefix, call, _ = source.partition("\ntry:\n    pm = _load_sripple()")
    assert call
    reference = Path(__file__).with_name("_notebook_bootstrap.py").read_text(encoding="utf8")
    if example == "wavefield_decomposition.ipynb":
        reference = reference.replace("synthetic_simulation.ipynb", example)
        reference = reference.replace('"steps.py"', '"wavefield.py"')
    expected = ast.parse(reference).body[1:]  # Skip the module docstring.
    actual = ast.parse(prefix).body
    assert sorted(ast.dump(node) for node in actual[:-1]) == sorted(ast.dump(node) for node in expected[:-1])
    assert ast.dump(actual[-1]) == ast.dump(expected[-1])


@pytest.mark.parametrize("case", ["root", "examples", "missing", "partial", "installed", "failed"])
def test_notebook_package_discovery(tmp_path, case, monkeypatch):
    examples = tmp_path / "examples"
    examples.mkdir()
    (examples / "synthetic_simulation.ipynb").touch()
    package = tmp_path / "src" / "sripple"
    if case != "missing":
        (package / "notebook").mkdir(parents=True)
        (package / "notebook" / "steps.py").touch()
        init = "from . import marker\n"
        if case == "failed":
            init += "import missing_sripple_test_dependency\n"
        (package / "__init__.py").write_text(init, encoding="utf8")
        (package / "marker.py").touch()
        if case != "partial":
            (tmp_path / "pyproject.toml").touch()

    # Only the temporary package should be discoverable during the probe.
    # Restore the original module cache even if the loader raises.
    monkeypatch.chdir(tmp_path if case == "root" else examples)
    monkeypatch.setattr(sys, "path", [])
    monkeypatch.setattr(sys, "meta_path", [PathFinder])
    with patch.dict(sys.modules):
        for key in list(sys.modules):
            if key == "sripple" or key.startswith("sripple."):
                del sys.modules[key]
        if case in ("missing", "partial", "failed"):
            missing = "missing_sripple_test_dependency" if case == "failed" else "sripple"
            with pytest.raises(ModuleNotFoundError) as exc:
                _load_sripple()
            assert exc.value.name == missing
            assert "sripple" not in sys.modules and "sripple.marker" not in sys.modules
        elif case == "installed":
            installed = types.ModuleType("sripple")
            sys.modules["sripple"] = installed
            assert _load_sripple() is installed
        else:
            loaded = _load_sripple()
            assert Path(loaded.__file__).parent == package
            assert loaded.marker is sys.modules["sripple.marker"]
            assert _load_sripple() is loaded
        assert sys.path == []
