"""Check the actual editable inputs, including the four original test geometries."""
import json
import subprocess
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pytest
from sripple.notebook import session as guide, steps

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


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
    ns = dict(state=guide.Session("profile run"), steps=steps, SHOW_DENSITY_PANEL=True)
    exec(next(s for s in cells if s.startswith("# USER PROFILE INPUTS")), ns)
    if case != "submerged":
        ns["WATER_DEPTH_M"] = water
    if case == "edited":
        ns["LAYERS"][0]["vs"] = vs[0]
    if case in ("halfspace", "one_layer"):
        soft = dict(vs=200., vp=400., density=1800., dp=.02, ds=.02)
        stiff = dict(vs=400., vp=800., density=2000., dp=.02, ds=.02)
        ns["LAYERS"] = [] if case == "halfspace" else [dict(thickness=10., **soft)]
        ns["HALFSPACE"] = soft if case == "halfspace" else stiff
    exec(next(s for s in cells if "state.start('profile'" in s), ns)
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


def test_only_one_example_and_no_path_injection():
    assert [p.name for p in EXAMPLES.iterdir() if p.is_file()] == ["synthetic_simulation.ipynb"]
    source = (EXAMPLES/"synthetic_simulation.ipynb").read_text(encoding="utf8")
    assert "from sripple.notebook import" in source and "sys.path" not in source
    assert "PROFILE_NAME" not in source


@pytest.mark.parametrize("case", ["root", "examples", "missing", "partial", "installed", "failed"])
def test_notebook_package_discovery(tmp_path, case):
    # Run the actual notebook loader with site packages disabled so the
    # development installation cannot make a broken fallback appear to work.
    book = json.loads((EXAMPLES / "synthetic_simulation.ipynb").read_text(encoding="utf8"))
    source = next("".join(c["source"]) for c in book["cells"]
                  if "def _load_sripple(" in "".join(c["source"]))
    loader = source.split("\ntry:\n    pm = _load_sripple()", 1)[0]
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
    if case in ("missing", "partial", "failed"):
        missing = "missing_sripple_test_dependency" if case == "failed" else "sripple"
        probe = f'''
try:
    _load_sripple()
except ModuleNotFoundError as exc:
    assert exc.name == {missing!r}
    assert "sripple" not in sys.modules and "sripple.marker" not in sys.modules
else:
    raise AssertionError("Incomplete or broken source tree accepted")
'''
    elif case == "installed":
        probe = '''
import types
installed = sys.modules["sripple"] = types.ModuleType("sripple")
assert _load_sripple() is installed
'''
    else:
        probe = f'''
package = _load_sripple()
assert Path(package.__file__).parent == Path({str(package)!r})
assert package.marker is sys.modules["sripple.marker"]
assert _load_sripple() is package
'''
    code = loader + "\nbefore = list(sys.path)\n" + probe + "\nassert sys.path == before"
    subprocess.run([sys.executable, "-I", "-S", "-c", code],
                   cwd=tmp_path if case == "root" else examples, check=True)
