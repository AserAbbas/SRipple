"""Regression tests for the remaining second-review items (0.1.5)."""
import numpy as np
import pytest
from _reference import continuum_root, halfspace_green

from sripple import tlm
from sripple.profile import (
    HalfSpace,
    Layer,
    SeabedProfile,
    complex_moduli,
    dp_from_bulk_shear,
)

WET_REV = ([6, 8], [250, 130, 350], [1600, 1520, 1750], [1900, 1700, 1950])
HIGH_LOSS = {"water_depth": 10, "dp": [0.02, 0.02, 0.01], "ds": [0.10, 0.30, 0.02]}


# ---------------------------------------------------------------- constitutive dissipation
def _dissipation(M, mu, eps):
    """-Im(sigma : conj(eps)) for isotropic complex moduli; >= 0 for a passive
    material in the exp(-i w t) convention."""
    lam = M - 2 * mu
    sig = lam * np.trace(eps) * np.eye(3) + 2 * mu * eps
    return -np.imag(np.sum(sig * np.conj(eps)))


@pytest.mark.parametrize("mat,damping", [
    (Layer(5.0, 200.0, 400.0, 1800.0, dp=0.01, ds=0.03), 0.0),          # zero bulk loss (boundary)
    (Layer(5.0, 200.0, 400.0, 1800.0, dp=0.03, ds=0.03), 0.0),
    (Layer(5.0, 90.0, 1520.0, 1600.0, dp=0.0003, ds=0.05), 0.0),        # marine mud
    (HalfSpace(400.0, 1800.0, 1950.0), 0.05),                           # scalar legacy law
])
def test_energy_dissipation_non_negative(mat, damping):
    M, mu = complex_moduli(mat, damping)
    rng = np.random.default_rng(1)
    hydro = np.eye(3) * (1 + 0.5j)
    dev = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], complex) * (0.3 - 1j)
    assert _dissipation(M, mu, hydro) >= -1e-9 * abs(M)
    assert _dissipation(M, mu, dev) > 0
    for _ in range(200):
        a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        eps = 0.5 * (a + a.T)
        assert _dissipation(M, mu, eps) >= -1e-9 * abs(M) * np.sum(np.abs(eps) ** 2)


def test_bulk_shear_helper_is_passive_and_consistent():
    vp, vs = 400.0, 200.0
    dp = dp_from_bulk_shear(vp, vs, dk=0.0, ds=0.03)
    assert dp == pytest.approx((4 / 3) * (vs / vp) ** 2 * 0.03)        # zero bulk loss boundary
    Layer(5.0, vs, vp, 1800.0, dp=dp_from_bulk_shear(vp, vs, 0.02, 0.03), ds=0.03)
    with pytest.raises(ValueError):
        dp_from_bulk_shear(vp, vs, -0.01, 0.03)


# ---------------------------------------------------------------- sensor residues
@pytest.mark.parametrize("water,dp,ds", [(None, 0.03, 0.03), (None, 0.15, 0.20), (30.0, 0.03, 0.03), (30.0, 0.20, 0.20)])
def test_damped_uz_and_pressure_residues(water, dp, ds):
    """Absolute uz Hankel coefficient |k Res G_zz| and pressure |K_w| |uz| at the
    complex Rayleigh/Scholte pole of an independent half-space formulation."""
    p = SeabedProfile.from_arrays([10.0], [200.0] * 2, [400.0] * 2, [1800.0] * 2, water_depth=water,
                                  dp=[dp] * 2, ds=[ds] * 2)
    f = 20.0; w = 2 * np.pi * f
    m = tlm.compute_modes(p, [f])
    j = 0
    kp = m.complex_wavenumber[0, j]
    h = 1e-6 * abs(kp)
    inv = lambda k: 1.0 / halfspace_green(np.array([k]), w, p)[0][0]
    res = 1.0 / ((inv(kp + h) - inv(kp - h)) / (2 * h))
    assert m.amplitude["uz"][0, j] == pytest.approx(abs(kp * res), rel=1e-4)
    if water is None:
        assert np.isnan(m.amplitude["p"][0, j])
    else:
        kw = halfspace_green(np.array([kp]), w, p)[1][0]
        assert m.amplitude["p"][0, j] == pytest.approx(abs(kw) * m.amplitude["uz"][0, j], rel=1e-4)


# ---------------------------------------------------------------- continuation
def test_review_high_loss_case_all_modes_are_continuum_roots():
    p = SeabedProfile.from_arrays(*WET_REV, **HIGH_LOSS)
    m = tlm.compute_modes(p, [80.0])
    assert np.isfinite(m.velocity).sum() == 13 and m.tracking_ok.all()
    w = 2 * np.pi * 80.0
    for kt in m.complex_wavenumber[0]:
        ke = continuum_root(p, kt, w, max_shift=5e-3)        # PMDL error up to ~0.3% on this branch set
        assert abs(kt / ke - 1) < 5e-3


def test_forced_failure_keeps_slots_and_strict_raises(monkeypatch):
    p = SeabedProfile.from_arrays(*WET_REV, **HIGH_LOSS)
    orig = tlm._solve_damped
    monkeypatch.setattr(tlm, "_solve_damped", lambda *a, **k: orig(*a, **{**k, "h_min": 0.25, "max_solves": 1}))
    m = tlm.compute_modes(p, [80.0])
    assert m.velocity.shape[1] == 13                          # slots kept, not removed
    failed = ~m.tracking_ok[0]
    assert failed.any() and np.all(np.isnan(m.velocity[0, failed])) and np.all(np.isnan(m.attenuation[0, failed]))
    assert np.all(np.isnan(m.amplitude["uz"][0, failed]))
    assert m.diagnostics["n_failed"][0] == failed.sum()
    with pytest.raises(RuntimeError, match="unresolved"):
        tlm.compute_modes(p, [80.0], strict=True)


def test_ranks_sorted_view_and_diagnostics():
    p = SeabedProfile.from_arrays(*WET_REV, **HIGH_LOSS)
    m = tlm.compute_modes(p, [80.0, 30.0])
    s = m.sorted_by_velocity()
    for row in s.velocity:
        r = row[np.isfinite(row)]
        assert np.all(np.diff(r) >= 0)
    for i in range(2):                                        # the permutation is undone by elastic_rank
        ok = np.isfinite(s.elastic_rank[i])
        back = np.full(m.velocity.shape[1], np.nan)
        back[s.elastic_rank[i][ok].astype(int)] = s.velocity[i][ok]
        assert np.array_equal(back, m.velocity[i], equal_nan=True)
        assert np.array_equal(s.amplitude["uz"][i][ok], m.amplitude["uz"][i][s.elastic_rank[i][ok].astype(int)])
    d = m.diagnostics
    assert d["n_elastic"].tolist() == np.isfinite(m.velocity).sum(1).tolist()
    assert np.all(d["max_ratio"] < 0.5) and np.all(d["eig_solves"] >= 2) and d["n_dof"] == m.n_dof


def test_frequency_order_and_amplitude_flag():
    p = SeabedProfile.from_arrays(*WET_REV, water_depth=10, dp=[0.01] * 3, ds=[0.03, 0.05, 0.01])
    a = tlm.compute_modes(p, [10.0, 30.0, 20.0])
    b = tlm.compute_modes(p, [20.0, 30.0, 10.0], amplitudes=False)
    nm = min(a.velocity.shape[1], b.velocity.shape[1])
    assert np.allclose(a.complex_wavenumber[::-1, :nm], b.complex_wavenumber[:, :nm], rtol=1e-12, equal_nan=True)
    assert b.amplitude == {}


@pytest.mark.slow
def test_elastic_reference_cache():
    f = np.arange(5.0, 40.1, 5.0)
    ref = tlm.elastic_reference(SeabedProfile.from_arrays(*WET_REV, water_depth=10), f)
    for ds in ([0.03, 0.05, 0.01], [0.06, 0.10, 0.02]):
        p = SeabedProfile.from_arrays(*WET_REV, water_depth=10, dp=[0.01] * 3, ds=ds)
        m1 = tlm.compute_modes(p, f); m2 = tlm.compute_modes(p, f, reference=ref)
        assert np.array_equal(m1.velocity, m2.velocity, equal_nan=True)
        assert np.array_equal(m1.attenuation, m2.attenuation, equal_nan=True)
        assert np.array_equal(m1.amplitude["uz"], m2.amplitude["uz"], equal_nan=True)
    with pytest.raises(ValueError, match="reference"):
        tlm.compute_modes(SeabedProfile.from_arrays([6, 8], [250, 131, 350], [1600, 1520, 1750], [1900, 1700, 1950],
                                                    water_depth=10, ds=[0.03] * 3), f, reference=ref)
    with pytest.raises(ValueError, match="reference"):
        tlm.compute_modes(SeabedProfile.from_arrays(*WET_REV, water_depth=10, ds=[0.03] * 3), f[:-1], reference=ref)


# ---------------------------------------------------------------- mesh controls
def test_water_refinement_control_and_convergence_check():
    p = SeabedProfile.from_arrays(*WET_REV, water_depth=10, dp=[0.01] * 3, ds=[0.03, 0.05, 0.01])
    m1 = tlm.compute_modes(p, [30.0], amplitudes=False)
    m2 = tlm.compute_modes(p, [30.0], mesh=tlm.MeshOptions(water_elements_per_wavelength=6.0), amplitudes=False)
    assert m2.n_dof > m1.n_dof
    cc = tlm.convergence_check(p, [30.0])
    assert cc["valid"] is True
    for key in ("elements_x1.5", "water_elements_x2", "pml_first_length_half", "n_pml_plus4"):
        assert cc[key]["unmatched"].sum() == 0 and cc[key]["n_failed"].sum() == 0
        assert cc[key]["max_rel_kr_all"] < 1e-3
    assert cc["water_elements_x2"]["max_rel_kr_all"] < 1e-6


def test_graded_water_mesh_acoustic_branch_case():
    """Soft layer over a stiff half-space under 200 m of water: branches above
    the water sound speed are retained by the graded mesh."""
    p = SeabedProfile.from_arrays([10], [200, 3000], [1600, 6000], [1800, 2500], water_depth=200, ds=[0.03, 0.02])
    g = tlm.compute_modes(p, [5.0, 15.0])
    c = tlm.compute_modes(p, [5.0, 15.0], mesh=tlm.MeshOptions(water_mesh="conservative"))
    assert g.n_dof < c.n_dof
    assert np.array_equal(np.isfinite(g.velocity), np.isfinite(c.velocity))
    assert np.nanmax(g.velocity) > 1500.0
    assert np.nanmax(np.abs(g.velocity / c.velocity - 1)) < 1e-6
    assert np.nanmax(np.abs(g.attenuation - c.attenuation) / np.abs(g.complex_wavenumber)) < 1e-6


# ---------------------------------------------------------------- v0.1.5 verification follow-up (0.1.6)
@pytest.mark.parametrize("k", [np.array([1.0 + 0.1j]), [1.0 + 0.1j], 1.0 + 0.1j, np.array([1.0 + 0.0j])])
def test_complex_k_rejected_by_all_exact_kernels(k):
    from sripple import exact as ex
    p = SeabedProfile.from_arrays([10.0], [200.0] * 2, [400.0] * 2, [1800.0] * 2, water_depth=30.0)
    for fn in (ex.seabed_impedance, ex.vertical_green, ex.water_stiffness):
        with pytest.raises(TypeError):
            fn(p, k, 2 * np.pi * 20.0)
    for kr in ([1.0, 2.0], np.array([1.0]), 1.0):                # real inputs unchanged
        ex.vertical_green(p, kr, 2 * np.pi * 20.0)


@pytest.mark.parametrize("args", [(float("nan"), 200.0, 0.01, 0.03), (400.0, -200.0, 0.01, 0.03),
                                  (400.0, 200.0, float("inf"), 0.03)])
def test_bulk_shear_helper_rejects_invalid(args):
    with pytest.raises(ValueError):
        dp_from_bulk_shear(*args)


def test_reference_and_mesh_option_validation():
    with pytest.raises(ValueError):
        tlm.elastic_reference(SeabedProfile.from_arrays(*WET_REV, water_depth=10), [20.0], vmin_factor=0.0)
    m = tlm.MeshOptions(order=5.0, n_pml=20.0)
    assert m.order == 5 and isinstance(m.order, int) and isinstance(m.n_pml, int)
    tlm.compute_modes(SeabedProfile.from_arrays(*WET_REV, water_depth=10), [20.0], mesh=m, amplitudes=False)
    with pytest.raises(ValueError):
        tlm.MeshOptions(order=5.5)


def _inject_failure(result, rows, slots):
    """Mark selected slots of a ModalResult as failed continuations."""
    for i in rows:
        for j in slots:
            if j < result.velocity.shape[1] and np.isfinite(result.velocity[i, j]):
                result.velocity[i, j] = np.nan; result.attenuation[i, j] = np.nan
                result.tracking_ok[i, j] = False; result.diagnostics["n_failed"][i] += 1
    return result


def _patched(monkeypatch, which, rows, slots):
    """Inject failures into the base run ("base") or the halved-PMDL variant
    ("pml_half") inside convergence_check."""
    orig = tlm.compute_modes
    default_mesh = tlm.MeshOptions()

    def fake(profile, f, mesh=default_mesh, *a, **k):
        r = orig(profile, f, mesh, *a, **k)
        base = tlm._resolve_mesh(profile, np.asarray(f), None)
        is_base = mesh == base
        if (which == "base" and is_base) or (which == "pml_half" and mesh.pml_first_length == 0.5 * base.pml_first_length):
            _inject_failure(r, rows, slots)
        return r
    monkeypatch.setattr(tlm, "compute_modes", fake)


P_MOD = {"water_depth": 10, "dp": [0.01] * 3, "ds": [0.03, 0.05, 0.01]}


def test_convergence_check_ordinary_case_valid():
    cc = tlm.convergence_check(SeabedProfile.from_arrays(*WET_REV, **P_MOD), [20.0, 30.0])
    assert cc["valid"] is True and "reason" not in cc
    assert cc["pml_first_length_half"]["max_rel_kr"].shape == (2,)       # per-frequency arrays kept


def test_convergence_check_base_only_failure(monkeypatch):
    _patched(monkeypatch, "base", rows=[1], slots=[0])
    cc = tlm.convergence_check(SeabedProfile.from_arrays(*WET_REV, **P_MOD), [20.0, 30.0])
    assert cc["valid"] is False and cc["base"]["n_failed"].tolist() == [0, 1]
    v = cc["elements_x1.5"]
    assert v["extra"][1] == 1 and v["compared"][1] == cc["base"]["n_elastic"][1] - 1


def test_convergence_check_variant_only_failure(monkeypatch):
    _patched(monkeypatch, "pml_half", rows=[0], slots=[0, 1])
    cc = tlm.convergence_check(SeabedProfile.from_arrays(*WET_REV, **P_MOD), [20.0, 30.0])
    assert cc["valid"] is False and cc["base"]["n_failed"].sum() == 0
    v = cc["pml_first_length_half"]
    assert v["n_failed"].tolist() == [2, 0] and v["unmatched"][0] == 2


def test_convergence_check_controlled_partial_failure(monkeypatch):
    p = SeabedProfile.from_arrays(*WET_REV, **HIGH_LOSS)
    orig = tlm._solve_damped
    monkeypatch.setattr(tlm, "_solve_damped", lambda *a, **k: orig(*a, **{**k, "h_min": 0.25, "max_solves": 1}))
    cc = tlm.convergence_check(p, [80.0])
    assert cc["valid"] is False and cc["base"]["n_failed"][0] > 0 and cc["base"]["n_elastic"][0] == 13
    assert cc["elements_x1.5"]["compared"][0] <= 13 - cc["base"]["n_failed"][0]


def test_convergence_check_all_unresolved(monkeypatch):
    _patched(monkeypatch, "base", rows=[0], slots=range(50))
    cc = tlm.convergence_check(SeabedProfile.from_arrays(*WET_REV, **P_MOD), [30.0])
    assert cc["valid"] is False and "no modes compared" in cc["reason"]
    assert np.isnan(cc["elements_x1.5"]["max_rel_kr_all"])            # never reported as zero error


def test_convergence_check_empty_band():
    cc = tlm.convergence_check(SeabedProfile.from_arrays(*WET_REV, water_depth=10), [20.0], vmax=30.0, vmin_factor=0.1)
    assert cc["base"]["n_elastic"].sum() == 0 and cc["valid"] is False
    assert np.isnan(cc["elements_x1.5"]["max_rel_kr_all"])


def test_solve_budget_is_enforced():
    p = SeabedProfile.from_arrays(*WET_REV, **HIGH_LOSS)
    e = tlm._assemble(p.elastic(), 80.0, tlm.MeshOptions()); d = tlm._assemble(p, 80.0, tlm.MeshOptions())
    for budget in (0, 1, 3):
        _, _, _, st, dg = tlm._solve_damped(e, d, 80.0, 0.7 * 130, 349.0, False, max_solves=budget)
        assert dg["eig_solves"] <= budget + 2                    # elastic + target + at most `budget` ramp solves
    _, _, _, st, dg = tlm._solve_damped(e, d, 80.0, 0.7 * 130, 349.0, False)
    assert st.all() and dg["eig_solves"] <= 162
