"""Regression tests for the second code review (22 November 2026)."""
import numpy as np
import pytest

from sripple import exact as ex
from sripple import tlm
from sripple.profile import HalfSpace, Layer, SeabedProfile, Water

REV = ([5, 3], [250, 150, 350], [496.31, 297.79, 694.83], [1800] * 3)
MODEL_I = ([5, 10, 10], [200, 300, 400, 500], [397.05, 595.57, 794.10, 992.62], [1800] * 4)


# ---------------------------------------------------------------- inputs, passivity
def test_passivity_rejects_negative_bulk_loss():
    with pytest.raises(ValueError, match="not passive"):
        Layer(5.0, 200.0, 400.0, 1800.0, dp=0.005, ds=0.03)       # bulk loss -0.0075 (review item 2)
    Layer(5.0, 200.0, 400.0, 1800.0, dp=0.01, ds=0.03)            # boundary: zero bulk loss, accepted
    Layer(5.0, 90.0, 1520.0, 1600.0, dp=0.0003, ds=0.05)          # marine mud: bound is 0.0047 * ds = 0.00023
    with pytest.raises(ValueError):
        Layer(5.0, 90.0, 1520.0, 1600.0, dp=0.0002, ds=0.05)
    with pytest.raises(ValueError):
        HalfSpace(200.0, 400.0, 1800.0, dp=0.0, ds=0.02)


@pytest.mark.parametrize("bad", [
    lambda: Layer(5.0, float("nan"), 400.0, 1800.0),
    lambda: Layer(float("inf"), 200.0, 400.0, 1800.0),
    lambda: Water(depth=float("inf")),
    lambda: Layer(5.0, 200.0, 400.0, 1800.0, dp=float("nan"), ds=0.02),
])
def test_non_finite_inputs_rejected(bad):
    with pytest.raises(ValueError):
        bad()


def test_compute_modes_input_validation():
    p = SeabedProfile.from_arrays(*MODEL_I)
    for kw in (dict(damping=float("nan")), dict(damping=-0.01), dict(n_jobs=0), dict(vmax=0.0)):
        with pytest.raises(ValueError):
            tlm.compute_modes(p, [20.0], **kw)
    for f in ([], [float("nan")], [-1.0]):
        with pytest.raises(ValueError):
            tlm.compute_modes(p, f)
    with pytest.raises(ValueError):
        tlm.MeshOptions(water_mesh="coarse")


def test_synthetic_records_input_validation():
    p = SeabedProfile.from_arrays([5.0], [150.0, 400.0], [1550.0, 1800.0], [1700.0, 1950.0])
    with pytest.raises(ValueError):
        ex.synthetic_vertical_records(p, [10.0], [5.0], max_refine=0, damping=0.02)
    with pytest.raises(ValueError):
        ex.synthetic_vertical_records(p, [], [5.0], damping=0.02)
    with pytest.raises(TypeError):
        ex.seabed_impedance(p, np.array([1.0 + 0.1j]), 2 * np.pi * 10.0)


def test_empty_mode_band():
    m = tlm.compute_modes(SeabedProfile.from_arrays(*MODEL_I), [20.0, 30.0], vmax=150.0, vmin_factor=0.5)
    assert m.velocity.shape == (2, 0)
    v, i = m.predominant()
    assert v.shape == (2,) and np.all(np.isnan(v)) and np.all(np.isnan(i))
    assert m.normalized_amplitude().shape == (2, 0)


# ---------------------------------------------------------------- exact solver
def test_exact_green_finite_at_large_k_and_static_limit():
    p = SeabedProfile.from_arrays([10.0], [200.0] * 2, [400.0] * 2, [1800.0] * 2)
    k = np.array([3000.0, 5000.0, 1e5])
    g = ex.vertical_green(p, k, 2 * np.pi * 20.0, 0.02)
    assert np.all(np.isfinite(g))
    assert np.allclose(k * g / ex.static_compliance(p, 0.02), 1.0, rtol=1e-5)


# ---------------------------------------------------------------- continuation
def _reference_continuation(p, f, n_steps=512):
    """Fine fixed-step path with secant prediction and one-to-one assignment."""
    from scipy.optimize import linear_sum_assignment
    pe = SeabedProfile.from_arrays(*REV)
    # Compare continuation on exactly the same pencil as the solver.
    mesh = tlm.MeshOptions.for_profile(pe, [f])
    se = tlm._assemble(pe, f, mesh)
    sd = tlm._assemble(p, f, mesh)
    w = 2 * np.pi * f
    Ae, Be, Ad, Bd = se.operator(w), -se.K2, sd.operator(w), -sd.K2
    lam = tlm._eig(Ae, Be, False)[0]; k = np.sqrt(lam.astype(complex))
    sel = np.where(np.isfinite(k) & (k.real > 0) & (np.abs(k.imag) <= 1e-6 * np.abs(k))
                   & (k.real >= w / 349.0) & (k.real <= w / (0.7 * 150.0)))[0]
    cur = np.sqrt(lam[sel][np.argsort(-k.real[sel])].astype(complex)); prev = cur
    for s in np.arange(1, n_steps + 1) / n_steps:
        kc = np.sqrt(tlm._eig(Ae + s * (Ad - Ae), Be + s * (Bd - Be), False)[0].astype(complex))
        kc = kc[np.isfinite(kc)]
        pred = 2 * cur - prev
        r, c = linear_sum_assignment(np.abs(kc[None, :] - pred[:, None]))
        prev, cur = cur, kc[c[np.argsort(r)]]
    return cur


@pytest.mark.slow
def test_high_loss_continuation_keeps_every_mode():
    p = SeabedProfile.from_arrays(*REV, dp=[0.04, 0.11, 0.01], ds=[0.10, 0.30, 0.02])
    m = tlm.compute_modes(p, [80.0])
    me = tlm.compute_modes(SeabedProfile.from_arrays(*REV), [80.0])
    assert np.isfinite(m.velocity).sum() == np.isfinite(me.velocity).sum()
    assert m.tracking_ok.all()
    kref = _reference_continuation(p, 80.0)
    assert len(np.unique(np.round(kref, 8))) == len(kref)
    assert np.max(np.abs(m.complex_wavenumber[0] - kref) / np.abs(kref)) < 1e-8


def test_explicit_zero_damping_uses_elastic_path():
    f = [5.0, 20.0, 50.0]
    m0 = tlm.compute_modes(SeabedProfile.from_arrays(*MODEL_I, dp=[0] * 4, ds=[0] * 4), f)
    me = tlm.compute_modes(SeabedProfile.from_arrays(*MODEL_I), f)
    assert np.array_equal(m0.velocity, me.velocity, equal_nan=True)
    assert np.nanmax(m0.attenuation) == 0.0


# ---------------------------------------------------------------- sensors
@pytest.mark.parametrize("dp,ds", [(0.03, 0.03), (0.15, 0.20)])
def test_radial_vertical_ratio_matches_damped_ellipticity(dp, ds):
    p = SeabedProfile.from_arrays([10.0], [200.0] * 2, [400.0] * 2, [1800.0] * 2, dp=[dp] * 2, ds=[ds] * 2)
    m = tlm.compute_modes(p, [20.0])
    w = 2 * np.pi * 20.0; kR = m.complex_wavenumber[0, 0]
    P, S, _, _ = ex._eigvectors(np.array([kR]), w, 400 * np.sqrt(1 - 2j * dp), 200 * np.sqrt(1 - 2j * ds), 1800.0, -1)
    E = np.stack([P, S], -1)[0]
    c = np.conj(np.linalg.svd(E[2:, :])[2][-1])            # traction-free surface
    u = E[:2, :] @ c
    r = m.amplitude["ux"][0, 0] / m.amplitude["uz"][0, 0]
    assert r == pytest.approx(abs(u[0] / u[1]), rel=1e-5)
    assert m.amplitude["exx"][0, 0] == pytest.approx(abs(kR) * m.amplitude["ux"][0, 0], rel=1e-12)


def test_das_gauge_factor_uses_complex_wavenumber():
    p = SeabedProfile.from_arrays([10.0], [200.0] * 2, [400.0] * 2, [1800.0] * 2, dp=[0.03] * 2, ds=[0.03] * 2)
    m = tlm.compute_modes(p, [20.0])
    k = m.complex_wavenumber[0, 0]
    L = 2 * np.pi / k.real                                   # one wavelength: real-k factor is ~0
    x = np.linspace(-L / 2, L / 2, 20001)
    integrate = getattr(np, 'trapezoid', None) or np.trapz   # NumPy < 2 has only trapz
    direct = abs(integrate(np.exp(1j * k * x), x) / L)
    got = m.sensor_amplitude("exx", gauge_length=L)[0, 0] / m.amplitude["exx"][0, 0]
    assert got == pytest.approx(direct, rel=1e-6) and got > 1e-3


# ---------------------------------------------------------------- water mesh
def test_graded_water_mesh_matches_conservative():
    args = ([6, 20], [40, 120, 300], [1480, 1520, 1650], [1450, 1650, 1900])
    p = SeabedProfile.from_arrays(*args, water_depth=70.0)
    f = [2.0, 6.0, 12.0]
    mg = tlm.compute_modes(p, f)
    mc = tlm.compute_modes(p, f, mesh=tlm.MeshOptions(water_mesh="conservative"))
    assert mg.n_dof < mc.n_dof
    assert np.array_equal(np.isfinite(mg.velocity), np.isfinite(mc.velocity))
    assert np.nanmax(np.abs(mg.velocity - mc.velocity) / mc.velocity) < 1e-6
