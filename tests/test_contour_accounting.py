# SPDX-License-Identifier: GPL-3.0-or-later
"""Contour and material checks for the public API."""
import warnings

import numpy as np
import pytest

import sripple as sr
from sripple import decomposition as dc


@pytest.mark.parametrize("vp", [[300, 500, 1000], [1500, 1600, 1800]])
def test_inclined_cut_over_guided_mode_on_land(vp):
    p = sr.SeabedProfile.from_arrays([5, 10], [150, 250, 500], vp, [1800, 1900, 2100])
    r = [5., 20., 40., 80.]
    out = sr.decompose_wavefield(p, 40, r, damping=.02, retry=False)
    assert out.contour == "inclined" and out.receiver_accepted.all()
    assert out.crossed_guided_indices == ((len(out.wavenumbers[0]) - 1,),)
    assert not out.retried.any()
    ref = sr.synthetic_sensor_records(p, [40.], r, damping=.02, rtol=1e-6)["uz"]
    np.testing.assert_allclose(out.reconstructed, ref, rtol=1e-4)


def test_cut_rotation_retains_physical_modes_and_total():
    p = sr.SeabedProfile.from_arrays([3, 7], [160, 270, 500], [320, 540, 1000],
                                      [1800, 1900, 2100])
    r = [5., 20., 40., 80.]
    a, b = [sr.decompose_wavefield(p, 40, r, damping=.02, contour=path, retry=False)
            for path in ("inclined", "vertical")]
    assert a.crossed_guided_indices == ((4,),)
    assert b.crossed_guided_indices == ((),)
    np.testing.assert_array_equal(a.guided_modes[0], b.guided_modes[0])
    np.testing.assert_allclose(a.reconstructed, b.reconstructed, rtol=1e-4)
    np.testing.assert_allclose(a.sv - b.sv, a.guided_modes[0][4:5], rtol=1e-5)


def test_residue_guard_on_both_sides_of_cut():
    branch = np.array([1+0j, 2+0j])
    pole = 1.0500001 + .1j

    def green(z):
        assert np.all(z.real > 1. + .5*z.imag)
        return 1/(z-pole)

    c = dc._checked_residue(green, pole, 1e-5, branch, .5)
    np.testing.assert_allclose(c, .5j*pole, rtol=1e-5)
    assert dc._checked_residue(green, 1.05+.1j, 1e-5, branch, .5) is None


def test_kelvin_voigt_extrapolation_warns_without_clipping():
    p = sr.SeabedProfile.from_arrays([5], [200, 400], [500, 1000], [1800, 2000],
                                      damping_model="kelvin_voigt", reference_frequency_hz=10.)
    with pytest.warns(RuntimeWarning, match="loss modulus") as seen:
        out = p.at_frequency(125., damping=.05)
    assert len(seen) == 1
    assert out.layers[0].ds == pytest.approx(.625)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p.at_frequency(99., damping=.05)
        p.at_frequency(125., damping=0.)

