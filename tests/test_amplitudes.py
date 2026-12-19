"""Seabed modal amplitudes against the exact frequency-wavenumber solution."""
import numpy as np
import pytest

from sripple import SeabedProfile, compute_modes, vertical_green, hankel_amplitude
from sripple.exact import seabed_impedance

CASES = {
    "reversal_wet": SeabedProfile.from_arrays([6, 8], [250, 130, 350], [1600, 1520, 1750], [1900, 1700, 1950], water_depth=10),
    "reversal_dry": SeabedProfile.from_arrays([6, 8], [250, 130, 350], [1600, 1520, 1750], [1900, 1700, 1950]),
    "twolayer_wet": SeabedProfile.from_arrays([8, 10], [150, 300, 450], [1550, 1650, 1800], [1750, 1900, 2000], water_depth=25),
}


@pytest.mark.parametrize("name", list(CASES))
def test_uz_amplitude_equals_exact_residue(name):
    prof = CASES[name]
    fs = [8.0, 18.0, 30.0]
    res = compute_modes(prof, fs)
    n_checked = 0
    for i, f in enumerate(fs):
        a = res.amplitude["uz"][i]; v = res.velocity[i]; amax = np.nanmax(a)
        for vj, aj in zip(v, a):
            if not np.isfinite(vj) or aj < 1e-3 * amax:
                continue                                   # negligible modes: residue not resolvable
            try:
                _, ref = hankel_amplitude(prof, f, vj)
            except ValueError:
                continue
            assert abs(aj / ref - 1) < 5e-3, (name, f, vj, aj, ref)
            n_checked += 1
    assert n_checked >= 5


def test_lamb_kernel_halfspace():
    """No water: exact kernel equals Lamb's closed form for a uniform half-space."""
    prof = SeabedProfile.from_arrays([5.0], [450, 450], [1800, 1800], [2000, 2000])
    w = 2 * np.pi * 10; vs, vp, rho = 450.0, 1800.0, 2000.0
    k = np.array([0.05, 0.3, 1.0])
    g = vertical_green(prof, k, w)
    def vsqrt(x):                                  # radiating branch: Re >= 0, nu = -i q if propagating
        nu = np.sqrt(x + 0j)
        return np.where((np.abs(nu.real) < 1e-12 * np.abs(nu)) & (nu.imag > 0), -nu, nu)
    nup = vsqrt(k**2 - (w / vp) ** 2); nus = vsqrt(k**2 - (w / vs) ** 2)
    kb2 = (w / vs) ** 2
    F = (2 * k**2 - kb2) ** 2 - 4 * k**2 * nup * nus
    lamb = kb2 * nup / (rho * vs**2 * F)
    assert np.allclose(np.abs(g), np.abs(lamb), rtol=1e-8)
    assert np.allclose(g, lamb, rtol=1e-8) or np.allclose(g, -lamb, rtol=1e-8)   # signed, incl. radiation


def test_sensor_consistency():
    prof = CASES["reversal_wet"]
    res = compute_modes(prof, [20.0])
    k = res.wavenumber[0]
    ok = np.isfinite(k)
    assert np.allclose(res.amplitude["exx"][0][ok], k[ok] * res.amplitude["ux"][0][ok])
    assert np.all(np.isnan(compute_modes(CASES["reversal_dry"], [20.0]).amplitude["p"]))
