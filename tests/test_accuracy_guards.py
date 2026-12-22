"""Regression checks for real mesh refinement, source geometry and spectral kernels."""

import numpy as np
import pytest
from _state_space_reference import green

import sripple as sr
from sripple.adaptive import _combine, _variants
from sripple.tlm import _element_sizes


def _layer(loss):
    return sr.SeabedProfile.from_arrays(
        [.9], [100., 400.], [1500., 800.], [1800., 2000.],
        dp=[loss, loss / 2], ds=[loss, loss / 2],
    )


@pytest.mark.parametrize("loss", [0.0, .02])
def test_single_element_solid_cannot_self_certify(loss):
    # Independent first-order traction/displacement propagator at 20 Hz.
    # The coefficient is |k / (d(1/Gzz)/dk)| at the elastic pole.
    model = _layer(loss)
    mesh = sr.MeshOptions.for_profile(model, [20.], order=1)
    budget = sr.AccuracyOptions(max_refinements=1)
    with pytest.raises(sr.AccuracyError) as error:
        sr.compute_modes_auto(model, [20.], mesh=mesh, accuracy=budget)
    checks = error.value.result.diagnostics["accuracy"]
    assert not checks["converged"]
    assert checks["last_comparisons"]["solid"]["max_relative_velocity"][0] > .001
    result = sr.compute_modes_auto(model, [20.])
    assert result.velocity.shape == (1, 1)
    assert result.run_metadata["settings"]["status"] == "verified"
    if loss:
        assert result.velocity[0, 0] == pytest.approx(352.387299688, rel=1e-5)
        assert result.attenuation[0, 0] == pytest.approx(.0040477903415, rel=1e-4)
    else:
        assert result.velocity[0, 0] == pytest.approx(352.305411685, rel=1e-5)
        assert result.amplitude["uz"][0, 0] == pytest.approx(9.55640705e-11, rel=1e-4, abs=0)


def test_thin_water_receives_a_real_refinement():
    model = sr.SeabedProfile.from_arrays([], [400.], [800.], [2000.], water_depth=2.)
    mesh = sr.MeshOptions.for_profile(model, [20.], order=1)
    result = sr.compute_modes_auto(
        model, [20.], mesh=mesh, strict=False, accuracy=sr.AccuracyOptions(max_refinements=1)
    )
    checks = result.diagnostics["accuracy"]
    assert not checks["converged"]
    assert checks["last_comparisons"]["water"]["max_relative_velocity"][0] > 1e-4
    speed = sr.compute_modes_auto(model, [20.]).velocity[0, 0]
    assert speed == pytest.approx(356.22758702, rel=1e-5)


def test_thin_layer_refinement_is_local_and_preserved_in_combined_mesh():
    mesh = sr.MeshOptions(water_elements_per_wavelength=3)
    choices = _variants(mesh, True)
    final = _combine(mesh, choices, choices)
    layers = [(5., 200.), (.001, 200.), (20., 400.)]
    _, before = _element_sizes(layers, 20., mesh, 1., 1.2)
    _, after = _element_sizes(layers, 20., final, 1., 1.2)
    assert np.count_nonzero(before == 1) == 1
    assert np.count_nonzero(after == 1) == 2
    assert len(after) < 30
    assert final.min_water_elements == 2


@pytest.mark.parametrize("field", ["min_elements_per_layer", "min_water_elements"])
@pytest.mark.parametrize("bad", [True, 0, 1.5])
def test_minimum_mesh_counts(field, bad):
    with pytest.raises(ValueError, match=field):
        sr.MeshOptions(**{field: bad})


@pytest.mark.parametrize("speed", [200., 400.])
def test_critical_green_invariant_under_identical_layer(speed):
    w = 40 * np.pi
    k = w / speed * np.array([1., 1.-1e-11, 1.+1e-11, 1.+2e-10])
    k = np.r_[k, -k]
    base = sr.SeabedProfile.from_arrays([], [200.], [400.], [1800.])
    split = sr.SeabedProfile.from_arrays([2.], [200.] * 2, [400.] * 2, [1800.] * 2)
    expected = sr.seabed_impedance(base, k, w)
    actual = sr.seabed_impedance(split, k, w)
    assert np.max(abs(actual - expected)) < 1e-10 * np.max(abs(expected))
    np.testing.assert_allclose(
        sr.vertical_green(split, k, w), sr.vertical_green(base, k, w), rtol=1e-9, atol=1e-21
    )


def test_true_contrast_at_propagation_threshold():
    model = sr.SeabedProfile.from_arrays(
        [1., 2.], [170., 200., 650.], [350., 400., 1300.], [1700., 1800., 2100.]
    )
    w = 40 * np.pi
    k = w / np.array([170., 350., 200., 400., -170., -400.])
    np.testing.assert_allclose(
        sr.vertical_green(model, k, w), [green(model, q, w) for q in k], rtol=1e-9, atol=1e-20
    )


@pytest.mark.parametrize("bad", [True, np.bool_(False), "1e-8", [1e-8], 1j])
def test_real_continuum_controls_and_phase(bad):
    with pytest.raises(ValueError, match="residual_tolerance"):
        sr.ContinuumOptions(residual_tolerance=bad)
    model = _layer(0.)
    reference = sr.solve_continuum_modes(model, [20.], [40 * np.pi / 352.3])
    shape = sr.mode_shape(reference, 0, 0)
    with pytest.raises(ValueError, match="phase_radians"):
        sr.displacement_snapshot(shape, [1., 2.], phase_radians=bad)


@pytest.mark.parametrize("bad", [True, np.bool_(True), np.complex128(1 + 2j)])
def test_real_spectral_coordinates_before_coercion(bad):
    model = _layer(0.)
    with pytest.raises(ValueError, match="frequencies"):
        sr.solve_continuum_modes(model, np.array([bad]), [.2])
    with pytest.raises((ValueError, TypeError)):
        sr.seabed_impedance(model, [bad, .3], 40 * np.pi)
    with pytest.raises(ValueError, match="w"):
        sr.vertical_green(model, [.1], bad)
    reference = sr.solve_continuum_modes(model, [20.], [40 * np.pi / 352.3])
    with pytest.raises(ValueError, match="depths"):
        sr.mode_shape(reference, 0, 0, depths=[0., bad])
    with pytest.raises(ValueError, match="offsets"):
        sr.displacement_snapshot(sr.mode_shape(reference, 0, 0), [0., bad])


def test_mode_shape_preserves_seed_column_even_with_a_gap():
    model = sr.SeabedProfile.from_arrays([5.], [120., 380.], [300., 760.], [1700., 2000.])
    seeds = 40 * np.pi / np.array([333.75, np.nan, 116.06])
    result = sr.solve_continuum_modes(model, [20.], seeds)
    assert result.accepted.tolist() == [[True, False, True]]
    for j, speed in [(0, 333.755755), (2, 116.064458)]:
        shape = sr.mode_shape(result, 0, j)
        assert shape.mode_index == j
        assert 40 * np.pi / shape.wavenumber.real == pytest.approx(speed, rel=1e-6)


@pytest.mark.parametrize("bad", [None, "False", 1])
def test_strict_and_info_flags_are_booleans(bad):
    model = _layer(.02)
    for field in ["strict", "return_info"]:
        with pytest.raises(ValueError, match=field):
            sr.synthetic_sensor_records(model, [20.], [20.], **{field: bad})
    with pytest.raises(ValueError, match="return_info"):
        sr.synthetic_vertical_records(model, [20.], [20.], return_info=bad)
    with pytest.raises(ValueError, match="strict"):
        sr.solve_continuum_modes(model, [20.], [.3], strict=bad)

