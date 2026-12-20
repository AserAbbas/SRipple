"""Check the receiver factors separately from any propagation correction."""
import numpy as np

from sripple import SeabedProfile, compute_modes, mode_shape, verify_modes


def test_vertical_source_receiver_ratio_matches_surface_eigenfunctions():
    # Lellouch, Shimony & Sinitsyn (2024), Eq. 1.
    # The vertical source factor cancels for the two channels of each mode.
    profile = SeabedProfile.from_arrays([10], [200,800], [400,1600], [1800,1800])
    result = compute_modes(profile, [15., 25., 35.])
    reference = verify_modes(result)
    valid = np.isfinite(result.velocity)
    assert np.all(valid.sum(axis=1) >= 2)
    for i, j in zip(*np.where(valid)):
        shape = mode_shape(reference, i, j, depths=np.array([0., 1.]))
        ratio = result.amplitude['ux'][i,j] / result.amplitude['uz'][i,j]
        expected = abs(shape.ux[0] / shape.uz[0])
        np.testing.assert_allclose(ratio, expected, rtol=1e-5)
