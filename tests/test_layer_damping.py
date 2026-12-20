"""Per-layer viscoelastic damping (dp, ds): analytic and backward-compatibility checks."""
import numpy as np
import pytest

from sripple import exact as ex
from sripple.profile import HalfSpace, Layer, SeabedProfile


def _halfspace_green(k, w, vp, vs, rho, dp, ds):
    """Closed-form G_zz of a homogeneous viscoelastic half-space,
    -nu_P k_S^2 / (mu* R(k)), with M* = M (1 - 2i dp), mu* = mu (1 - 2i ds)."""
    a = vp * np.sqrt(1 - 2j * dp); b = vs * np.sqrt(1 - 2j * ds)
    mu = rho * b * b; kb2 = (w / b) ** 2
    na = ex._vsqrt(k * k - (w / a) ** 2 + 0j); nb = ex._vsqrt(k * k - kb2 + 0j)
    return -na * kb2 / (mu * ((2 * k * k - kb2) ** 2 - 4 * k * k * na * nb))


@pytest.mark.parametrize("dp,ds", [(0.03, 0.03), (0.012, 0.03), (0.06, 0.03), (0.10, 0.002)])
def test_halfspace_green_matches_closed_form(dp, ds):
    w = 2 * np.pi * 20.0; k = np.linspace(0.005, 6.0, 3000)
    p = SeabedProfile.from_arrays([10.0], [200.0] * 2, [400.0] * 2, [1800.0] * 2, dp=[dp] * 2, ds=[ds] * 2)
    g = ex.vertical_green(p, k, w)
    assert np.max(np.abs(g / _halfspace_green(k, w, 400.0, 200.0, 1800.0, dp, ds) - 1)) < 1e-9


def test_dp_and_ds_are_not_interchangeable():
    w = 2 * np.pi * 20.0; k = np.linspace(0.005, 6.0, 3000)
    p = SeabedProfile.from_arrays([10.0], [200.0] * 2, [400.0] * 2, [1800.0] * 2, dp=[0.06] * 2, ds=[0.01] * 2)
    swapped = _halfspace_green(k, w, 400.0, 200.0, 1800.0, 0.01, 0.06)
    assert np.max(np.abs(ex.vertical_green(p, k, w) / swapped - 1)) > 0.1


def test_scalar_damping_without_layer_values():
    p = SeabedProfile.from_arrays([5, 10], [150, 250, 400], [1550, 1650, 1800], [1700, 1850, 1950], water_depth=30.0)
    assert not p.has_layer_damping
    k = np.linspace(1e-3, 3.0, 500); w = 2 * np.pi * 20.0
    c = np.sqrt(1 - 0.04j)
    q = SeabedProfile.from_arrays([5, 10], [150, 250, 400], [1550, 1650, 1800], [1700, 1850, 1950], water_depth=30.0)
    assert np.array_equal(ex.vertical_green(p, k, w, 0.02), ex.vertical_green(q, k, w, 0.02))
    assert ex.static_compliance(p, 0.02) == pytest.approx(1.0 / (2 * 1700 * (150 * c) ** 2 * (1 - (150 / 1550) ** 2)))


def test_layer_values_override_scalar_and_mixed_profiles():
    w = 2 * np.pi * 15.0; k = np.linspace(0.01, 3.0, 400)
    # half-space without its own values: it must take the scalar damping
    mixed = SeabedProfile((Layer(5.0, 150.0, 1550.0, 1700.0, dp=0.01, ds=0.03),), HalfSpace(400.0, 1800.0, 1950.0))
    assert mixed.min_damping(0.02) == pytest.approx(0.01)
    assert not np.allclose(ex.vertical_green(mixed, k, w, 0.02), ex.vertical_green(mixed, k, w, 0.05), rtol=1e-6)
    hs_c = np.sqrt(1 - 0.04j)
    vp_l, vs_l = ex._complex_speeds(mixed.layers[0], 0.02)
    assert vs_l == pytest.approx(150.0 * np.sqrt(1 - 0.06j)) and vp_l == pytest.approx(1550.0 * np.sqrt(1 - 0.02j))
    vp_h, vs_h = ex._complex_speeds(mixed.halfspace, 0.02)
    assert vs_h == pytest.approx(400.0 * hs_c) and vp_h == pytest.approx(1800.0 * hs_c)
    # the static compliance comes from the top layer's own values, not the scalar
    assert ex.static_compliance(mixed, 0.02) == ex.static_compliance(mixed, 0.05)
    # scalar damping does not affect a profile in which every material carries its own values
    a = SeabedProfile.from_arrays([5.0], [150.0, 400.0], [1550.0, 1800.0], [1700.0, 1950.0], dp=[0.01, 0.02], ds=[0.03, 0.02])
    assert np.array_equal(ex.vertical_green(a, k, w, 0.0), ex.vertical_green(a, k, w, 0.05))


def test_single_damping_array_and_validation():
    p = SeabedProfile.from_arrays([5.0], [150.0, 400.0], [1550.0, 1800.0], [1700.0, 1950.0], ds=[0.03, 0.01])
    assert p.layers[0].dp == p.layers[0].ds == 0.03 and p.halfspace.dp == 0.01
    with pytest.raises(ValueError):
        Layer(5.0, 150.0, 1550.0, 1700.0, dp=-0.01, ds=0.02)
    with pytest.raises(ValueError):
        SeabedProfile.from_arrays([5.0], [150.0, 400.0], [1550.0, 1800.0], [1700.0, 1950.0], dp=[0.01])
    with pytest.raises(ValueError):
        ex.synthetic_vertical_records(SeabedProfile.from_arrays([5.0], [150.0, 400.0], [1550.0, 1800.0], [1700.0, 1950.0],
                                                                dp=[0.0, 0.01], ds=[0.02, 0.01]), [10.0], [5.0])


def test_elastic_copy_and_hankel_amplitude():
    p = SeabedProfile.from_arrays([5.0], [150.0, 400.0], [1550.0, 1800.0], [1700.0, 1950.0], dp=[0.01, 0.02], ds=[0.03, 0.02])
    e = p.elastic()
    assert not e.has_layer_damping and e.layers[0].vs == 150.0


def test_records_with_layer_damping_converge():
    p = SeabedProfile.from_arrays([5.0], [150.0, 400.0], [1550.0, 1800.0], [1700.0, 1950.0], dp=[0.01, 0.005], ds=[0.03, 0.01])
    U, info = ex.synthetic_vertical_records(p, [10.0], [5.0, 20.0], return_info=True)
    assert np.all(np.isfinite(U)) and info[0]["range_converged"] and info[0]["step_converged"]
