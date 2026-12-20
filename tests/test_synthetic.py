"""The predominant mode should follow the maximum of a beamformed synthetic image."""
import numpy as np
import pytest

from sripple import (
    SeabedProfile,
    compute_modes,
    fdbf_power,
    pick_maximum,
    synthetic_vertical_records,
)


@pytest.mark.slow
def test_predominant_follows_beamformed_image():
    prof = SeabedProfile.from_arrays([6, 8], [250, 130, 350], [1600, 1520, 1750], [1900, 1700, 1950], water_depth=10)
    f = np.arange(4, 40.01, 1.0)
    offsets = np.arange(20, 170.01, 1.0)
    vel = np.arange(100, 400.1, 1.0)
    U = synthetic_vertical_records(prof, f, offsets, damping=0.02)
    vmax = pick_maximum(fdbf_power(U, offsets, f, vel), vel)
    vpred, _ = compute_modes(prof, f).predominant("uz")
    within = np.abs(vmax - vpred) / vpred < 0.03
    assert within.mean() > 0.85
