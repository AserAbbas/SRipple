"""Elastic waveform checks for surface, water and buried receivers."""

import warnings

import numpy as np
import pytest

import sripple as sr
from sripple import _waveform_checks
from sripple.notebook import helpers


@pytest.mark.parametrize("water", [None, sr.Water(10.)])
def test_elastic_contour_matches_independent_decomposition(water):
    profile = sr.SeabedProfile(
        (sr.Layer(7., 200., 1500., 1800., 0., 0.),),
        sr.HalfSpace(400., 1700., 1900., 0., 0.), water,
    )
    r = [2., 10., 30.]
    result = sr.decompose_wavefield(profile, 20., r, contour="elastic")
    assert result.receiver_accepted.all()
    values, diagnostics = sr.synthetic_vertical_records(
        profile, [20.], r, rtol=1e-7, return_info=True
    )
    assert diagnostics[0]["step_converged"] and diagnostics[0]["range_converged"]
    np.testing.assert_allclose(values, result.total, rtol=1e-6)


@pytest.mark.parametrize("direction, component, factor", [
    ("vertical", "uz", 2/3), ("radial", "ux", 1.), ("transverse", "ut", 2/3),
])
def test_static_halfspace_limit(direction, component, factor):
    # Boussinesq and Cerruti surface solutions for Poisson ratio 1/3.
    # Low kr also checks that Hankel tails retain their singular terms.
    halfspace = sr.HalfSpace(200., 400., 1800.)
    r = np.array([1., 2.])
    data = sr.synthetic_sensor_records(
        sr.SeabedProfile((), halfspace), [.01], r, damping=0.,
        source_direction=direction, components=component, rtol=1e-6,
    )
    scaled = data[component][0] * (2*np.pi*halfspace.density*halfspace.vs**2*r)
    np.testing.assert_allclose(scaled.real, factor, rtol=1e-6)
    assert np.max(abs(scaled.imag)) < .001


@pytest.mark.parametrize("law", ["hysteretic", "kjartansson", "kelvin_voigt"])
def test_zero_loss_across_laws_and_signed_offsets(law):
    profile = helpers.make_profile(
        [], dict(vs=250., vp=1500., density=1900., ds=.02, dp=.01),
        water_depth_m=10., damping_mode="elastic", damping_model=law,
        reference_frequency_hz=20.,
    )
    assert profile.max_damping(1.) == 0.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _waveform_checks.warn_time_law(profile)
    args = dict(source_direction="radial", components=("ux", "uz", "exx", "p"))
    result = sr.synthetic_sensor_records(profile, [10., 35.], [-5., 5.], **args)
    reference = sr.synthetic_sensor_records(
        profile.elastic(), [10., 35.], [5.], damping=0., **args
    )
    for channel, values in result.items():
        np.testing.assert_allclose(values[:, 0], -values[:, 1], rtol=1e-8)
        np.testing.assert_allclose(values[:, 1], reference[channel][:, 0], rtol=1e-8)


def test_mixed_loss_preserves_material_ratios_and_checks_gauges():
    layer = sr.Layer(5., 200., 900., 1800., .02, .02)
    model = sr.SeabedProfile((layer,), sr.HalfSpace(400., 1700., 1950.))
    r = [4., 6.]
    with pytest.raises(ValueError, match="Missing dp/ds"):
        sr.synthetic_sensor_records(model, [20.], r)
    data, diag = sr.synthetic_sensor_records(
        model, [20.], r, damping=0., components="ux", return_info=True,
        observables=lambda values, f: {"gauge": np.diff(values["ux"])/2},
    )
    assert "gauge" in str(diag[0]["convergence_drivers"])
    explicit = sr.SeabedProfile((layer,), sr.HalfSpace(400., 1700., 1950., 0., 0.))
    other = sr.synthetic_sensor_records(explicit, [20.], r, components="ux", damping=.03)
    np.testing.assert_allclose(data["ux"], other["ux"], rtol=1e-5)
    elastic = sr.synthetic_sensor_records(model.elastic(), [20.], r, damping=0., components="ux")
    assert np.linalg.norm(data["ux"]-elastic["ux"]) > .01*np.linalg.norm(elastic["ux"])


def test_buried_elastic_reciprocity():
    profile = sr.SeabedProfile(
        (sr.Layer(7., 200., 1500., 1800., 0., 0.),),
        sr.HalfSpace(400., 1700., 1900., 0., 0.), sr.Water(10.),
    )

    def solve(zs, zr, direction, component):
        return sr.synthetic_sensor_records(
            profile, [20.], [2., 10., 20.], source_depth_m=zs, receiver_depth_m=zr,
            source_direction=direction, components=component, rtol=1e-6,
        )[component]

    np.testing.assert_allclose(
        solve(4., 10., "vertical", "ux"), -solve(10., 4., "radial", "uz"), rtol=1e-6
    )
    np.testing.assert_allclose(
        solve(-2., -4., "monopole", "p"), solve(-4., -2., "monopole", "p"), rtol=1e-6
    )


def test_elastic_fixed_grid_does_not_silently_change_solver():
    profile = sr.SeabedProfile((), sr.HalfSpace(200., 400., 1800.))
    with pytest.raises(ValueError, match="Remove n_k and v_floor"):
        sr.synthetic_vertical_records(profile, [5.], [1.], damping=0., n_k=1000)

