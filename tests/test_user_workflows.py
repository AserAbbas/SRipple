"""Protect the user-facing behavior independently of any particular viewer."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import sripple as sr

EXAMPLES = Path(__file__).resolve().parents[1]/"examples"
from sripple.notebook import helpers as ui
from sripple.notebook import session as guide
from sripple.notebook import simulation as sim


@pytest.mark.parametrize("name",["synthetic_simulation", "wavefield_decomposition"])
def test_editable_settings_and_notebook_credit(name):
    book=json.loads((EXAMPLES/(name+".ipynb")).read_text(encoding="utf-8"))
    first="".join(book["cells"][0]["source"])
    assert all(t in first for t in ("Aser Abbas",sr.__version__,"Cite the method","Cite the software"))
    assert book["metadata"]["sripple"]["expected_version"] == sr.__version__
    settings=[]
    for c in book["cells"]:
        if c["cell_type"]!="code":
            continue
        assert c["execution_count"] is None and not c["outputs"]
        m=c["metadata"]
        if "hide-input" in m["tags"]:
            assert m["jupyter"]["source_hidden"] and not m["jupyter"].get("outputs_hidden",False)
        else:
            assert "parameters-editable" in m["tags"]
            assert not m.get("jupyter",{}).get("source_hidden")
            settings.append("".join(c["source"]))
    text="\n".join(settings)
    assert "OUTPUT_FOLDER" in text and "FIGURE_DPI" in text and "SAVE_PDF" in text
    assert "import " not in text and "plt." not in text and "steps." not in text


def test_stale_state_and_failed_rerun():
    ns={"groups":[{"x": np.array([1.,2.])}],"scale":"linear"}
    run=guide.Session("solve plot save")
    run.start("solve",ns)
    run.finish("solve",ns,"groups")
    run.start("plot",ns)
    run.finish("plot",ns,"scale")
    ns["groups"][0]["x"][0]=3
    with pytest.raises(RuntimeError,match="groups changed"):
        run.start("save",ns)
    run.start("solve",ns)
    with pytest.raises(RuntimeError,match="Run the solve"):
        run.start("save",ns)
    run.finish("solve",ns,"groups")
    run.start("plot",ns)
    run.finish("plot",ns,"scale")
    run.start("save",ns)


@pytest.mark.parametrize("bad",[[], [10.,10.], [np.nan], [0], [4,1], ["ten"], [True]])
def test_grid_reports_field(bad):
    with pytest.raises(ValueError,match="OFFSETS_M"):
        guide.grid(bad,"OFFSETS_M")


def test_actionable_input_errors():
    with pytest.raises(ValueError,match="Half-space.*ratio"):
        ui.make_profile([],{"vs": 200,"vp": 400,"density": 1800,"ds": 2},water_depth_m=None)
    with pytest.raises(ValueError,match="Half-space.*thickness"):
        ui.make_profile([],{"thickness": 4,"vs": 200,"vp": 400,"density": 1800},water_depth_m=None)
    with pytest.raises(ValueError,match="Receiver group 1.*x_m"):
        sim.receiver_groups(None,[{"type": "vertical_displacement"}])
    with pytest.raises(ValueError,match="100 Hz.*decrease sample_interval"):
        sr.prepare_source("ricker",record_duration=2,sample_interval=.005,max_frequency=100)
    with pytest.raises(ValueError,match="FIGURE_DPI"):
        ui._figure_settings(0, True)


def test_display_controls_never_modify_trace_data(tmp_path):
    t=np.arange(20)*.005
    data=np.sin(t[:,None]*60)*np.array([[1.,2.,3.]])
    original=data.copy()
    g={"x_m": np.array([2.,4.,6.]),"time_s": t,"traces": data,"label": "Vertical",
           "unit": "m","component": "uz","type": "vertical_displacement"}
    with pytest.raises(ValueError,match="TIME_LIMITS_S"):
        sim.plot_waterfall(g,time_limits=(1,2))
    a=sim.plot_waterfall(g,normalization="trace")
    b=sim.plot_waterfall(g,normalization="global",time_limits=(0,.07))
    assert not np.array_equal(a.axes[0].lines[0].get_xdata(),b.axes[0].lines[0].get_xdata())
    np.testing.assert_array_equal(data,original)
    old=ui._figure_options
    try:
        ui._figure_settings(100,True)
        ui.save_figure(b,tmp_path,"draw.png")
        assert (tmp_path/"draw.pdf").read_bytes().startswith(b"%PDF")
        assert plt.imread(tmp_path/"draw.png").size>0
    finally:
        ui._figure_settings(*old)
        plt.close(a)
        plt.close(b)
