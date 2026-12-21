"""Exercise notebook views against the public numerical results."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sripple.notebook import helpers as ui


@pytest.fixture
def layers():
    return ui.make_profile(
        [{"thickness": 10., "vs": 200., "vp": 400., "density": 1800., "dp": .01, "ds": .025}],
        {"vs": 800., "vp": 1600., "density": 1800., "dp": .0063, "ds": .0063},
        water_depth_m=None,
    )


def test_speed_view_and_shape_export(layers, tmp_path):
    modal = ui.run_modes(layers, [30., 35.], accuracy_checks=False)
    original = modal.complex_wavenumber.copy()
    reference = ui.run_continuum_comparison(modal, allow_unchecked=True)
    assert reference.accepted[0, 0]
    ui.export_continuum(reference, tmp_path)
    assert (tmp_path / "continuum_comparison.csv").stat().st_size > 0
    try:
        plot = ui.plot_modal_results(
            modal, "ux", mode_order="speed", allow_unchecked=True, max_modes=2
        )
        assert len(plot.axes[0].lines) >= 2
        ui.build_mode_shape_plots(
            modal, tmp_path, reference=reference, frequency_hz=30.2,
            mode_ranks=[0], allow_unchecked=True,
        )
        with np.load(tmp_path / "mode_shapes.npz") as data:
            assert data["frequency_hz"] == 30.
            assert np.isfinite(data["ux"]).all()
            np.testing.assert_allclose(data["wavenumber"][0], reference.complex_wavenumber[0, 0])
        settings = json.loads((tmp_path / "mode_shape_settings.json").read_text("utf-8"))
        assert settings["absolute_source_strength_included"] is False
        np.testing.assert_array_equal(modal.complex_wavenumber, original)
    finally:
        plt.close("all")


def test_love_status_survives_export(layers, tmp_path):
    result = ui.run_love_modes(layers, [12., 24.])
    assert result.accepted.any()
    ui.export_love(result, tmp_path)
    with np.load(tmp_path / "love_modes.npz") as data:
        np.testing.assert_array_equal(data["accepted"], result.accepted)
        np.testing.assert_array_equal(data["branch_status"], result.branch_status)
    with pytest.raises(FileExistsError):
        ui.export_love(result, tmp_path)

