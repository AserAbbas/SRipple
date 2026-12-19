"""Exercise the release notebook's model selection and its saved settings."""
import json
import sys
from pathlib import Path

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import notebook_steps as steps
import notebook_session as guide
import notebook_helpers as ui


@pytest.mark.parametrize("name,vs,water", [
    ("water_reversal", [250, 130, 350], 10.),
    ("dry_reversal", [250, 130, 350], None),
    ("dry_halfspace", [200], None),
    ("dry_layer", [200, 400], None),
])
def test_selected_profile(name, vs, water, tmp_path):
    ns = dict(PROFILE_NAME=name, LAYERS=[], HALFSPACE={}, WATER_DEPTH_M=99.)
    rows, base, depth = steps.profile_inputs(name, [], {}, 99.)
    ns["selected_inputs"] = rows, base, depth
    model = ui.make_profile(rows, base, water_depth_m=depth,
                            damping_model="kjartansson", reference_frequency_hz=20.)
    assert [m.vs for m in (*model.layers, model.halfspace)] == vs
    assert depth == water
    assert model.min_damping(0.) > 0.
    state = guide.Session("model run")
    state.finish("model", ns, " ".join(ns))
    state.record(tmp_path, ns)
    out = json.loads((tmp_path/"notebook_settings.json").read_text(encoding="utf8"))["settings"]
    assert out == dict(PROFILE_NAME=name, LAYERS=rows, HALFSPACE=base, WATER_DEPTH_M=depth)
    ns["PROFILE_NAME"] = "custom"
    with pytest.raises(RuntimeError, match="PROFILE_NAME"):
        state.start("run", ns)
    base["vs"] = 0.
    assert steps.profile_inputs(name, [], {}, None)[1]["vs"] == vs[-1]


def test_custom_and_unknown_profile():
    assert steps.profile_inputs("custom", [], {"vs":183.}, 9.) == ([], {"vs":183.}, 9.)
    for invalid in (None, "dry", "", 1, []):
        with pytest.raises(ValueError, match="PROFILE_NAME.*dry_halfspace"):
            steps.profile_inputs(invalid, [], {}, None)
