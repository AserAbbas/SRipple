"""Viscoelastic thin-layer modes: complex wavenumbers k = k_r + i alpha."""
import numpy as np
import pytest

from sripple import exact as ex
from sripple import tlm
from sripple.profile import SeabedProfile

from _reference import continuum_root


def _rayleigh_root(a, b, c):
    F = lambda c: (2 - c * c / (b * b)) ** 2 - 4 * np.sqrt(1 - c * c / (a * a)) * np.sqrt(1 - c * c / (b * b))
    for _ in range(80):
        dc = 1e-8 * c
        c = c - F(c) * dc / (F(c + dc) - F(c))
    return c


@pytest.mark.parametrize("dp,ds", [(0.012, 0.03), (0.06, 0.03), (0.10, 0.002)])
def test_halfspace_rayleigh_root(dp, ds):
    p = SeabedProfile.from_arrays([10.0], [200.0] * 2, [400.0] * 2, [1800.0] * 2, dp=[dp] * 2, ds=[ds] * 2)
    m = tlm.compute_modes(p, [20.0], amplitudes=False)
    w = 2 * np.pi * 20.0
    kt = w / m.velocity[0, 0] + 1j * m.attenuation[0, 0]
    kR = w / _rayleigh_root(400 * np.sqrt(1 - 2j * dp), 200 * np.sqrt(1 - 2j * ds), 186.0)
    assert abs(kt.real / kR.real - 1) < 1e-6 and abs(kt.imag / kR.imag - 1) < 1e-5


@pytest.mark.parametrize("water", [None, 30.0])
def test_layered_modes_match_continuum_roots(water):
    """Every returned mode (including modes trapped below the faster top layer
    of the dry reversal profile, which the surface determinant cannot see) is a
    root of the independent boundary-condition matrix, found by a guarded
    refinement that rejects branch jumps."""
    if water is None:
        p = SeabedProfile.from_arrays([5, 3], [250, 150, 350], [496.31, 297.79, 694.83], [1800] * 3,
                                      dp=[0.01, 0.02, 0.005], ds=[0.025, 0.04, 0.01])
        fs = [10.0, 40.0, 90.0]
    else:
        p = SeabedProfile.from_arrays([4, 12], [90, 180, 350], [1520, 1600, 1750], [1600, 1800, 1950],
                                      water_depth=water, dp=[0.005, 0.004, 0.002], ds=[0.03, 0.02, 0.01])
        fs = [10.0, 40.0]
    m = tlm.compute_modes(p, fs)
    fine = tlm.compute_modes(p, fs, mesh=tlm.MeshOptions(pml_first_length=0.25, pml_growth=1.25, n_pml=62), amplitudes=False)
    n = 0
    for i, f in enumerate(fs):
        w = 2 * np.pi * f
        for j in np.where(np.isfinite(m.velocity[i]))[0]:
            kt = m.complex_wavenumber[i, j]
            ke = continuum_root(p, kt, w, max_shift=5e-3)
            # default mesh: the half-space (PMDL) error dominates near f_max (alpha 1.6e-3 at 90 Hz) ...
            assert abs(kt.real / ke.real - 1) < 2e-4 and abs(kt.imag / ke.imag - 1) < 2e-3
            # ... refine first length AND growth for newly included near-cutoff modes; retain total depth
            kf = fine.complex_wavenumber[i, j]
            assert abs(kf.real / ke.real - 1) < 1e-4 and abs(kf.imag / ke.imag - 1) < 5e-4
            assert m.attenuation[i, j] > 0
            n += 1
    assert n >= 6


@pytest.mark.slow
def test_damped_mode_count_and_order_follow_elastic():
    args = ([4, 12], [90, 180, 350], [1520, 1600, 1750], [1600, 1800, 1950])
    f = np.arange(4.0, 60.1, 4.0)
    me = tlm.compute_modes(SeabedProfile.from_arrays(*args, water_depth=30.0), f, amplitudes=False)
    md = tlm.compute_modes(SeabedProfile.from_arrays(*args, water_depth=30.0, dp=[0.01] * 3, ds=[0.04] * 3), f,
                           amplitudes=False)
    assert np.array_equal(np.isfinite(me.velocity), np.isfinite(md.velocity))
    assert np.nanmax(np.abs(md.velocity - me.velocity) / me.velocity) < 0.1


def test_elastic_profile_has_zero_attenuation_and_scalar_damping_matches_modulus():
    args = ([5, 10, 10], [200, 300, 400, 500], [397.05, 595.57, 794.10, 992.62], [1800] * 4)
    me = tlm.compute_modes(SeabedProfile.from_arrays(*args), [20.0])
    assert np.all(me.attenuation[np.isfinite(me.velocity)] == 0)
    # scalar damping uses a constant loss ratio on all materials; homogeneous check against the Rayleigh root
    p = SeabedProfile.from_arrays([10.0], [200.0] * 2, [400.0] * 2, [1800.0] * 2)
    m = tlm.compute_modes(p, [20.0], amplitudes=False, damping=0.02)
    w = 2 * np.pi * 20.0
    kR = w / _rayleigh_root(400 * np.sqrt(1 - 0.04j), 200 * np.sqrt(1 - 0.04j), 186.0)
    assert abs(m.attenuation[0, 0] / kR.imag - 1) < 1e-5
    assert m.modal_damping[0, 0] == pytest.approx(m.attenuation[0, 0] / m.wavenumber[0, 0])
