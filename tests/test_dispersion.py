"""Phase velocities against analytic solutions and disba."""
import numpy as np
import pytest
from scipy.optimize import brentq

from sripple import SeabedProfile, compute_modes

disba = pytest.importorskip("disba")


def _disba_modes(profile, f, nmodes=8):
    rows = []
    if profile.water is not None:
        w = profile.water
        rows.append([w.depth / 1e3, w.sound_speed / 1e3, 0.0, w.density / 1e3])
    rows += [[l.thickness / 1e3, l.vp / 1e3, l.vs / 1e3, l.density / 1e3] for l in profile.layers]
    hs = profile.halfspace
    rows.append([1.0, hs.vp / 1e3, hs.vs / 1e3, hs.density / 1e3])
    pd = disba.PhaseDispersion(*np.array(rows).T, dc=0.00002)
    out = []
    for m in range(nmodes):
        try:
            c = pd(np.array([1 / f]), mode=m, wave="rayleigh")
        except disba.DispersionError:
            # A higher mode may have no solution at this frequency.
            c = None
        if c is not None and len(c.velocity):
            v = c.velocity[0] * 1e3
            if not out or abs(v - out[-1]) > 0.02:      # disba sometimes repeats a mode
                out.append(v)
    return np.array(out)


PROFILES = {
    "reversal_wet": SeabedProfile.from_arrays([6, 8], [250, 130, 350], [1600, 1520, 1750], [1900, 1700, 1950], water_depth=10),
    "twolayer_wet": SeabedProfile.from_arrays([8, 10], [150, 300, 450], [1550, 1650, 1800], [1750, 1900, 2000], water_depth=25),
    "twolayer_dry": SeabedProfile.from_arrays([8, 10], [150, 300, 450], [1550, 1650, 1800], [1750, 1900, 2000]),
    "mud_wet": SeabedProfile.from_arrays([1.3, 4.2, 3.5], [33, 31, 73, 237], [1462, 1478, 1526, 1779], [1350, 1580, 1770, 1870], water_depth=70),
}


@pytest.mark.parametrize("name", list(PROFILES))
def test_velocities_match_disba(name):
    prof = PROFILES[name]
    fs = [3.0, 9.0, 20.0] if name != "mud_wet" else [2.0, 6.0, 12.0]
    res = compute_modes(prof, fs, amplitudes=False)
    for i, f in enumerate(fs):
        v = res.velocity[i][np.isfinite(res.velocity[i])]
        ref = _disba_modes(prof, f)
        assert len(ref) > 0
        ref = ref[ref < prof.halfspace.vs - 1.0]       # solver band: trapped modes below Vs_hs - 1
        for vr in ref:                                 # every disba mode is found
            assert np.min(np.abs(v - vr)) / vr < 2e-4, (name, f, vr, v)


def _rayleigh_speed(vs, vp):
    a = lambda c: (2 - c**2 / vs**2) ** 2 - 4 * np.sqrt(1 - c**2 / vp**2) * np.sqrt(1 - c**2 / vs**2)
    return brentq(a, 0.5 * vs, 0.9999 * vs)


# Deep-water interface equation, Carcione et al. (2018), Eq. 9, doi:10.1093/gji/ggy262.
def _scholte_speed(vs, vp, rho, cw, rw):
    def f(c):
        return ((2 - c**2 / vs**2) ** 2 - 4 * np.sqrt(1 - c**2 / vp**2) * np.sqrt(1 - c**2 / vs**2)
                + (rw / rho) * (c**4 / vs**4) * np.sqrt(1 - c**2 / vp**2) / np.sqrt(1 - c**2 / cw**2))
    return brentq(f, 0.3 * vs, 0.9999 * vs)


def test_uniform_halfspace_rayleigh():
    prof = SeabedProfile.from_arrays([20.0], [300, 300], [1700, 1700], [1900, 1900])
    res = compute_modes(prof, [10.0, 30.0], amplitudes=False)
    cr = _rayleigh_speed(300, 1700)
    assert np.allclose(res.velocity[:, 0], cr, rtol=1e-4)


def test_uniform_halfspace_scholte_deep_water():
    # water deep compared with the wavelength: interface (Scholte) wave limit
    prof = SeabedProfile.from_arrays([20.0], [300, 300], [1700, 1700], [1900, 1900], water_depth=200)
    res = compute_modes(prof, [30.0], amplitudes=False)
    cs = _scholte_speed(300, 1700, 1900, 1500, 1000)
    assert abs(res.velocity[0, 0] - cs) / cs < 1e-4
    assert cs < _rayleigh_speed(300, 1700)
