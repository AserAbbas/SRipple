"""Independent displacement, analytical and paper checks for decomposition."""
from dataclasses import replace

import numpy as np
import pytest

import sripple as sr


def model(ratio=2., d=.0125, law='hysteretic'):
    return sr.SeabedProfile.from_arrays([], [200], [ratio*200], [1800], dp=[d],
                                        ds=[d], damping_model=law, reference_frequency_hz=33.)


def test_pole_and_path_bookkeeping():
    r = np.arange(1., 48., 2.)
    a = sr.decompose_wavefield(model(), 20., r)
    b = sr.decompose_wavefield(model(), 20., r, contour="vertical")
    np.testing.assert_allclose(a.wavenumbers[0], [.67362346895+.008418978102j], rtol=1e-9)
    np.testing.assert_allclose(a.additional_poles, 0)
    assert np.linalg.norm(b.additional_poles) > .01*np.linalg.norm(b.total)
    np.testing.assert_allclose(a.sv, b.sv, rtol=1e-6)
    np.testing.assert_allclose(a.p, b.p+b.additional_poles, rtol=1e-6)
    np.testing.assert_allclose(a.rayleigh+a.p+a.sv, a.total, rtol=1e-7)
    assert a.accepted[0] and b.accepted[0]


@pytest.mark.parametrize('law', ['hysteretic','kjartansson','kelvin_voigt'])
def test_compare_existing_independent_real_wavenumber_solver(law):
    p = model(law=law)
    r = [20., 1., 66., 20.]
    freqs = [20., 10., 20.]
    a = sr.decompose_wavefield(p, freqs, r)
    expected = sr.synthetic_sensor_records(p, freqs, r, damping=0, integration="split", rtol=1e-5)['uz']
    assert a.p.shape == (3, 4)
    np.testing.assert_allclose(a.reconstructed, expected, rtol=5e-5)
    np.testing.assert_array_equal(a.p[0], a.p[2])
    np.testing.assert_array_equal(a.total[:,0], a.total[:,3])


@pytest.mark.parametrize('ratio', [1.6, 1.8, 2., 2.5, 3., 4.])
def test_velocity_ratios(ratio):
    a = sr.decompose_wavefield(model(ratio), 20., [1, 20, 50, 100])
    assert a.closure_error[0] < 1e-5


def test_elastic_axis_matches_halfspace():
    p = model(d=0.)
    a = sr.decompose_wavefield(p, 20., [2, 10, 30], contour='elastic')
    assert a.p is None and a.sv is None
    assert a.closure_error[0] < 1e-6


@pytest.mark.parametrize("ratio,expected", [(1.2,.00031404),(3.,3.54974)])
def test_paper_models_at_resonance(ratio, expected):
    p = sr.SeabedProfile.from_arrays([10.], [200, ratio*200], [600, ratio*600], [1800]*2)
    k = {1.2: .14438374565354, 3.: .060849982962624}[ratio]
    r = 2*np.pi/k * np.array([.1, 1, 10, 100])
    x = sr.decompose_wavefield(p, 5, r, contour='elastic')
    np.testing.assert_allclose(abs(x.branch_sum[0,-1]/x.rayleigh[0,-1]), expected, rtol=.001)
    assert abs(x.additional_poles[0,0]) > .1*abs(x.total[0,0])
    assert x.accepted.all()


def test_two_layers_both_damped():
    p = sr.SeabedProfile.from_arrays([10], [250,500], [500,1000], [1800]*2,
                                    dp=[.02,.01], ds=[.02,.01])
    r = np.arange(1,48,2)
    x = sr.decompose_wavefield(p, 14, r)
    ref = sr.synthetic_sensor_records(p, [14.], r, damping=0., rtol=1e-5, integration='split')
    np.testing.assert_allclose(x.reconstructed, ref['uz'], rtol=2e-4)
    assert x.accepted.all()


def test_strict_and_diagnostic_modes():
    with pytest.raises(sr.DecompositionError):
        sr.decompose_wavefield(model(), 20, [1,20], rtol=1e-16)
    with pytest.warns(RuntimeWarning, match="Unresolved"):
        out = sr.decompose_wavefield(model(), 20, [1,20], rtol=1e-16, strict=False)
    assert not out.accepted.any()


def test_invalid_input():
    with pytest.raises(ValueError, match="dry"):
        sr.decompose_wavefield(replace(model(), water=sr.Water(5)), 20., 5.)
    for args in [{}, {'contour':'elastic'}, {'contour':'bad'}, {'damping':-1}, {'rtol':0}]:
        with pytest.raises(ValueError):
            sr.decompose_wavefield(model(), [20], [1] if args else [0], **args)
    for freq in [[], [np.nan], [-1], [2j], [[1,2]]]:
        with pytest.raises(ValueError):
            sr.decompose_wavefield(model(), freq, [1.])
