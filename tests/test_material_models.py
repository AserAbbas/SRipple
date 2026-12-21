"""Material-law checks independent of the implementation of complex_moduli."""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

import sripple as sr
from sripple.notebook import helpers as ui
from sripple.notebook import steps as steps
from sripple.profile import complex_moduli


def make(law="kelvin_voigt", *, loss=.02, ref=20., layered=False):
    return sr.SeabedProfile.from_arrays(
        [10.] if layered else [], [200., 400.] if layered else [200.],
        [400., 800.] if layered else [400.], [1800.] * (1+int(layered)),
        ds=None if loss is None else [loss]*(1+int(layered)),
        damping_model=law, reference_frequency_hz=ref,
    )


@pytest.mark.parametrize("law", ["hysteretic", "kjartansson", "kelvin_voigt"])
def test_modulus_and_rayleigh_root(law):
    f = np.array([10., 20., 40.])
    p = make(law)
    w = 2*np.pi*f
    G = 1800. * 200.**2
    if law == "kelvin_voigt":
        eta = .04*G/(40*np.pi)
        mu = G - 1j*w*eta
    elif law == "hysteretic":
        mu = np.full(3, G*(1-.04j))
    else:
        theta = np.arctan(.04)
        mu = G*np.cos(theta/2)**2*(-1j*f/20)**(2*theta/np.pi)
    values = np.array([complex_moduli(p.at_frequency(x).halfspace) for x in f])
    np.testing.assert_allclose(values, np.column_stack((4*mu,mu)), rtol=2e-14)
    rayleigh = brentq(lambda x: (2-x*x)**2 - 4*np.sqrt(1-x*x)*np.sqrt(1-x*x/4), .8, .99)
    expected = w/(rayleigh*np.sqrt(mu/1800.))
    result = sr.compute_modes(p, f, strict=True)
    np.testing.assert_allclose(result.complex_wavenumber[:,0], expected, rtol=2e-6)
    np.testing.assert_allclose(result.attenuation[:,0], expected.imag, rtol=2e-6)
    assert result.run_metadata["damping_model"] == law
    assert result.run_metadata["effective_materials"][0]["damping_law"] == law
    assert result.run_metadata["effective_materials"][0]["mu"] == pytest.approx(mu[1])


@pytest.mark.parametrize("law", sr.DAMPING_MODELS)
def test_scalar_equals_explicit(law):
    a, b = make(law), make(law, loss=None)
    f = [10., 40.]
    x = sr.compute_modes(a, f)
    y = sr.compute_modes(b, f, damping=.02)
    np.testing.assert_allclose(x.complex_wavenumber, y.complex_wavenumber, rtol=1e-12)
    for m in sr.DAMPING_MODELS:
        converted = b.convert_damping_model(m, 20., damping=.02)
        np.testing.assert_allclose(complex_moduli(converted.at_frequency(20).halfspace),
                                   complex_moduli(a.at_frequency(20).halfspace), rtol=2e-14)


@pytest.mark.parametrize("law", ["current", "frequency_independent", "kramers_kronig", "Kelvin"])
def test_only_canonical_names(law):
    with pytest.raises(ValueError, match="kelvin_voigt"):
        make(law)
    with pytest.raises(ValueError, match="kelvin_voigt"):
        make().convert_damping_model(law,20.)


def test_kelvin_reference_and_high_frequency():
    with pytest.raises(ValueError, match="reference_frequency_hz"):
        make(ref=None)
    p = make()
    with pytest.raises(ValueError, match="at_frequency"):
        complex_moduli(p.halfspace)
    # No artificial clipping above the input ratio bound.
    assert complex_moduli(p.at_frequency(600.).halfspace)[1] == pytest.approx(1800*200**2*(1-1.2j))
    q = p.convert_damping_model("kelvin_voigt", 40.)
    assert q.halfspace.ds == pytest.approx(.04)
    for f in (1., 20., 60.):
        assert complex_moduli(p.at_frequency(f).halfspace) == pytest.approx(complex_moduli(q.at_frequency(f).halfspace))
    with pytest.raises(ValueError, match="not passive"):
        sr.SeabedProfile.from_arrays([], [200], [400], [1800], dp=[.001], ds=[.02],
                                    damping_model="kelvin_voigt", reference_frequency_hz=20)


def test_kelvin_love_and_transverse():
    p = make(layered=True)
    for f in (10.,30.):
        h = make("hysteretic", layered=True, loss=.02*f/20)
        a, b = [sr.compute_love_modes(m, [f]) for m in (p,h)]
        assert np.isfinite(a.velocity).any()
        np.testing.assert_allclose(a.complex_wavenumber,b.complex_wavenumber,rtol=1e-9)
        options = {"source_direction": "transverse","components": "ut","rtol": 1e-4}
        y = [sr.synthetic_sensor_records(m,[f],[10.,15.],**options)["ut"] for m in (p,h)]
        np.testing.assert_allclose(*y, rtol=1e-9)


def test_notebook_and_cache(monkeypatch):
    a = ui.make_profile([],{"vp": 400,"vs": 200,"density": 1800,"ds": .02,"dp": .02},
                        water_depth_m=None,damping_model="kelvin_voigt",reference_frequency_hz=20)
    from matplotlib import pyplot as plt
    monkeypatch.setattr(plt, "show", lambda: None)
    b, figure = steps.simulation_profile(
        [], {"vp": 400,"vs": 200,"density": 1800,"ds": .02,"dp": .02},
        None, 1500., 1000., "per_material", .02, "kelvin_voigt", 20., None, 15., True)
    plt.close(figure)
    assert a == b == make()
    assert "Kelvin" in ui._law_label(a)
    ref = sr.elastic_reference(a,[10.])
    with pytest.raises(ValueError,match="reference"):
        sr.compute_modes(make(ref=30.), [10.], reference=ref)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sr.to_time_domain([1],[1],profile=a)


def test_low_frequency_kelvin_vertical_grid():
    from sripple.synthetics import synthetic_sensor_records
    p = sr.SeabedProfile.from_arrays(
        [6., 8.], [250., 130., 350.], [1600., 1520., 1750.], [1900., 1700., 1950.],
        dp=[.005, .006, .003], ds=[.03, .04, .015], water_depth=10.,
        damping_model="kelvin_voigt", reference_frequency_hz=20.)
    args = {"components": "uz", "rtol": 1e-4, "max_refine": 10, "strict": True, "return_info": True}
    r = np.arange(20., 80.01, 2.)
    small, info = synthetic_sensor_records(p, [.5], r, max_samples=2_000_000, **args)
    large, _ = synthetic_sensor_records(p, [.5], r, max_samples=5_000_000, **args)
    assert info[0]["n_k"] <= 2_000_000
    assert info[0]["range_converged"] and info[0]["step_converged"]
    assert "deformed" in info[0]["method"]
    # Keep the original budget test on the real-axis grid as an
    # independent comparison for the automatically selected contour.
    split, real_info = synthetic_sensor_records(
        p, [.5], r, max_samples=2_000_000, integration="split", **args
    )
    assert real_info[0]["n_k"] <= 2_000_000 and real_info[0]["tail_panels"] > 0
    np.testing.assert_allclose(small["uz"], split["uz"], rtol=1e-4, atol=0.)
    np.testing.assert_allclose(small["uz"], large["uz"], rtol=1e-4, atol=0.)
