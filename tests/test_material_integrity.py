"""Check model arithmetic before a numerical solver or mesh check can mask it."""
import numpy as np
import pytest
from scipy.optimize import brentq

import sripple as sr
from sripple.profile import complex_moduli, dp_from_bulk_shear


def test_rayleigh_root_and_stored_modulus_agree_with_independent_formula():
    # The half-space Rayleigh cubic in x = (c_R / Vs)^2 is independent
    # of the thin-layer discretization. Equal P and S losses preserve x.
    vs, vp, rho = 300, 1600, 1800
    beta = (vs / vp)**2
    x = brentq(lambda t: t**3 - 8*t**2 + (24-16*beta)*t - 16*(1-beta), 0, 1)
    expected = 2*np.pi*20 / (vs*np.sqrt(x*(1-0.04j)))
    solid = sr.HalfSpace(*map(np.int32, (vs, vp, rho)), ds=0.02)
    result = sr.compute_modes_auto(sr.SeabedProfile((), solid), [20.0])
    assert result.diagnostics["accuracy"]["converged"]
    assert result.velocity.shape == (1, 1)
    np.testing.assert_allclose(result.complex_wavenumber[0, 0], expected, rtol=1e-8, atol=0)
    assert result.run_metadata["effective_materials"][0]["M"] == rho*vp**2*(1-0.04j)


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.float32, np.float64])
def test_normalize_all_physical_properties_before_arithmetic(dtype):
    layer = sr.Layer(*map(dtype, (5, 300, 1600, 1800)), ds=np.float32(0.025))
    water = sr.Water(*map(dtype, (10, 1500, 1000)))
    assert all(type(x) is float for obj in (layer, water) for x in vars(obj).values())
    assert complex_moduli(layer)[0].real == 4_608_000_000.0
    expected = dp_from_bulk_shear(1600., 300., 0.01, 0.03)
    assert dp_from_bulk_shear(dtype(1600), dtype(300), 0.01, 0.03) == expected


@pytest.mark.parametrize("invalid", [True, np.bool_(True), np.complex128(0.1+1j), np.array([0.1])])
def test_invalid_scalars_rejected_before_coercion(invalid):
    with pytest.raises(ValueError, match="thickness"):
        sr.Layer(invalid, 200, 400, 1800)
    with pytest.raises(ValueError, match="vs"):
        sr.SeabedProfile.from_arrays([], [invalid], [400], [1800])
    with pytest.raises(ValueError, match="ds"):
        sr.SeabedProfile.from_arrays([], [200], [400], [1800], ds=[invalid])
    with pytest.raises(ValueError, match="depth"):
        sr.Water(invalid)
    with pytest.raises(ValueError, match="velocity_rtol"):
        sr.AccuracyOptions(velocity_rtol=invalid)
    with pytest.raises(ValueError, match="max_refinements"):
        sr.AccuracyOptions(max_refinements=invalid)
    with pytest.raises(ValueError, match="order"):
        sr.MeshOptions(order=invalid)
    with pytest.raises(ValueError, match="frequencies"):
        sr.compute_modes(sr.SeabedProfile((), sr.HalfSpace(200, 400, 1800)), [10., invalid])


def test_cache_hit_validates_damping_first():
    profile = sr.SeabedProfile((), sr.HalfSpace(300, 1600, 1800))
    mesh = sr.MeshOptions.for_profile(profile, [20.])
    cache = sr.ElasticReferenceCache()
    cache.get_or_build(profile, [20.], mesh)
    before = cache.stats()
    with pytest.raises(ValueError, match="damping"):
        cache.get_or_build(profile, [20.], mesh, damping=False)
    assert cache.stats() == before


def test_velocity_order_preserves_pick_column_and_original_rank():
    profile = sr.SeabedProfile((), sr.HalfSpace(300, 1600, 1800))
    result = sr.ModalResult(np.array([20.]), np.array([[220., 210.]]),
                            {"uz": np.array([[1., 2.]])}, profile)
    ordered = result.sorted_by_velocity()
    speed, column = ordered.predominant()
    confidence = ordered.predominant_confidence(relative_tolerance=0.01)
    assert speed[0] == 210. and column[0] == confidence["mode_index"][0] == 0
    assert ordered.elastic_rank[0, int(column[0])] == 1

