"""Local distribution, migration and notebook metadata checks."""
import json
from pathlib import Path

import numpy as np
import pytest

import sripple as sr
from sripple import continuum, control, modal_result, tlm, version


@pytest.mark.parametrize("law", ["hysteretic", "kjartansson", "kelvin_voigt"])
def test_read_modal_identifiers(tmp_path, law):
    profile = sr.SeabedProfile.from_arrays([], [200], [400], [1800],
        ds=[.03], damping_model=law, reference_frequency_hz=20)
    result = sr.compute_modes(profile, [12.], strict=True)
    dest = tmp_path / "new.npz"
    result.save(dest)
    with np.load(dest, allow_pickle=False) as a:
        old = dict(a)
    manifest = json.loads(str(old["manifest"].item()))
    assert manifest["format"] == "sripple.result"
    manifest["format"] = "scholte_pm.result"
    old["manifest"] = np.array(json.dumps(manifest))
    legacy = tmp_path / "legacy.npz"
    np.savez_compressed(legacy, **old)
    manifest["format"] = "seisripple.result"
    old["manifest"] = np.array(json.dumps(manifest))
    previous = tmp_path / "previous.npz"
    np.savez_compressed(previous, **old)
    for file in (dest, legacy, previous):
        restored = sr.load_result(file)
        assert restored.profile == profile
        np.testing.assert_array_equal(restored.complex_wavenumber, result.complex_wavenumber)


def test_notebook_identity():
    for name in ("synthetic_simulation",):
        path = Path(__file__).resolve().parents[1] / "examples" / (name + ".ipynb")
        b = json.loads(path.read_text(encoding="utf8"))
        assert b["metadata"]["sripple"]["expected_version"] == sr.__version__
        code = "".join("".join(c["source"]) for c in b["cells"] if c["cell_type"] == "code")
        assert "import sripple" in code and "import scholte_pm" not in code


def test_compatibility_exports_match_their_definitions():
    assert sr.__version__ == version.__version__
    assert continuum.CalculationInterrupted is control.CalculationInterrupted
    assert tlm.ModalResult is modal_result.ModalResult
    assert tlm._positive_gauge_length is modal_result._positive_gauge_length
