"""0.1.10: refined default half-space (PMDL) mesh and cutoff diagnostics."""
import numpy as np
import pytest
from scipy.optimize import brentq, linear_sum_assignment

from sripple import (
    HalfSpace,
    MeshOptions,
    SeabedProfile,
    __version__,
    compute_modes,
    legacy_search_band,
)

REV = {"thickness": [6, 8], "vs": [250, 130, 350], "vp": [1600, 1520, 1750], "density": [1900, 1700, 1950]}
EDT2 = {"thickness": [5, 3], "vs": [250, 150, 350], "vp": [500, 300, 700], "density": [1800] * 3,
            "dp": [.025, .04, .01], "ds": [.025, .04, .01]}
REFERENCE = MeshOptions(pml_first_length=0.0625, pml_growth=1.0625, n_pml=230)


def _depth(m):
    return m.pml_first_length * (m.pml_growth ** m.n_pml - 1) / (m.pml_growth - 1)


def _matched(r, ref, i):
    """One-to-one (Hungarian) matching of the complex wavenumbers at row i;
    the mode counts must agree."""
    a = r.complex_wavenumber[i][np.isfinite(r.velocity[i])]
    b = ref.complex_wavenumber[i][np.isfinite(ref.velocity[i])]
    assert len(a) == len(b)
    cost = np.abs(a[:, None] - b[None, :]) / np.abs(b[None, :])
    rr, cc = linear_sum_assignment(cost)
    return np.flatnonzero(np.isfinite(r.velocity[i]))[rr], a[rr], b[cc]


def test_version_and_defaults():
    assert __version__ == "0.6.0"
    m = MeshOptions()
    assert (m.pml_first_length, m.pml_growth, m.n_pml) == (0.5, 1.5, 35)
    old = MeshOptions(pml_first_length=1.0, pml_growth=2.0, n_pml=20)
    assert _depth(m) >= _depth(old)          # truncation depth not reduced


@pytest.mark.parametrize("water", [None, 10.0])
def test_default_mesh_matches_reference(water):
    """Strongly trapped modes (decay ratio >= 0.65): default mesh within 1e-5
    (Re k) and 5e-5 (alpha) of a 0.0625 m / growth 1.0625 reference."""
    p = SeabedProfile.from_arrays(**REV, water_depth=water, dp=[.005, .006, .003], ds=[.03, .04, .015])
    f = [5.0, 15.0, 30.0]
    r = compute_modes(p, f, amplitudes=False)
    ref = compute_modes(p, f, mesh=REFERENCE, amplitudes=False)
    n = 0
    for i in range(len(f)):
        cols, a, b = _matched(r, ref, i)
        for j, k, q in zip(cols, a, b):
            if r.weakly_decaying()[i, j]:
                continue
            assert abs(k.real / q.real - 1) < 1e-5 and abs(k.imag / q.imag - 1) < 5e-5
            n += 1
    assert n >= 8


def _rayleigh_ratio(nu):
    """Elastic Rayleigh speed / Vs from the Rayleigh function (independent)."""
    g = (1 - 2 * nu) / (2 * (1 - nu))            # (Vs/Vp)^2
    f = lambda x: (2 - x * x) ** 2 - 4 * np.sqrt(1 - x * x) * np.sqrt(1 - g * x * x)
    return brentq(f, 0.5, 0.999999)


def test_valid_damped_mode_above_elastic_vs():
    """Homogeneous half-space with Dp = Ds = 0.35 (review case): the exact pole
    k = w / (c_R sqrt(1 - 2iD)) travels faster than the elastic Vs."""
    D = 0.35
    p = SeabedProfile((), HalfSpace(200.0, 400.0, 1800.0, D, D), None)
    f = np.array([5.0, 10.0, 20.0])
    r = compute_modes(p, f)
    cR = 200.0 * _rayleigh_ratio(1 / 3)
    exact = 2 * np.pi * f / (cR * np.sqrt(1 - 2j * D))
    k = r.complex_wavenumber[:, 0]
    np.testing.assert_allclose(k, exact, rtol=1e-6)
    assert np.all(r.velocity[:, 0] > 200.0) and r.above_cutoff[:, 0].all()
    assert not r.weakly_decaying()[:, 0].any()
    v, _j = r.predominant("uz", exclude=r.weakly_decaying())
    np.testing.assert_allclose(v, r.velocity[:, 0])


def test_decay_ratio_independent():
    p = SeabedProfile.from_arrays(**EDT2)
    r = compute_modes(p, [10.0, 29.0])
    hs = p.halfspace
    w = 2 * np.pi * r.frequency[:, None]
    ks2 = w * w / (hs.vs ** 2 * (1 - 2j * hs.ds))
    with np.errstate(invalid="ignore"):
        nu = np.sqrt(r.complex_wavenumber ** 2 - ks2)
    nu = np.where(nu.real < 0, -nu, nu)
    expect = np.where(np.isfinite(r.velocity), nu.real / np.abs(nu), np.nan)
    np.testing.assert_allclose(r.halfspace_decay_ratio, expect, rtol=1e-12, equal_nan=True)
    assert np.array_equal(r.weakly_decaying(0.65), np.isfinite(expect) & (expect < 0.65))
    with pytest.raises(ValueError):
        r.weakly_decaying(0.0)


def test_cutoff_flags_and_exclusion_mask():
    p = SeabedProfile.from_arrays(**EDT2)
    r = compute_modes(p, [29.0, 10.0])
    g = r.cutoff_gap
    assert np.array_equal(r.above_cutoff, np.isfinite(r.velocity) & (r.velocity >= 350.0))
    assert np.array_equal(r.near_cutoff(0.01), np.isfinite(g) & (g <= 0.01))
    assert r.above_cutoff.any()
    v_ex, _j_ex = r.predominant("uz", exclude=r.above_cutoff)
    assert np.all(v_ex < 350.0)
    c = r.predominant_confidence("uz", relative_tolerance=0.01, exclude=r.above_cutoff)
    np.testing.assert_array_equal(c["velocity"], v_ex)
    with pytest.raises(ValueError):
        r.predominant("uz", exclude=np.zeros(3, bool))
    with pytest.raises(ValueError):
        r.near_cutoff(0.0)


def test_legacy_search_band_reproduces_017_rule():
    p = SeabedProfile.from_arrays(**EDT2)
    kw = legacy_search_band(p)
    assert kw == {"vmin_factor": 0.7, "vmax": 349.0}
    r = compute_modes(p, [29.0], **kw)
    v = r.velocity[np.isfinite(r.velocity)]
    assert v.max() < 350.0 and len(v) == 2     # 0.1.7 reported 2 modes at 29 Hz

