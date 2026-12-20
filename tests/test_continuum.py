"""Continuum roots, physical shapes and failure guards against independent oracles."""
import numpy as np
import pytest
from _state_space_reference import boundary as state_boundary
from scipy.linalg import svdvals
from scipy.optimize import brentq

from sripple import (
    CalculationCancelled,
    ContinuumError,
    ContinuumOptions,
    HalfSpace,
    Layer,
    RunControl,
    SeabedProfile,
    Water,
    compute_modes,
    displacement_snapshot,
    mode_shape,
    solve_continuum_modes,
    verify_modes,
)
from sripple.continuum import _boundary, _water_terms


def rayleigh(vs,vp):
    return brentq(lambda c:(2-c*c/vs**2)**2-4*np.sqrt(1-c*c/vp**2)*np.sqrt(1-c*c/vs**2),.5*vs,.999999*vs)


def reversal(wet=True,elastic=False):
    return SeabedProfile.from_arrays([6,8],[250,130,350],[1600,1520,1750],[1900,1700,1950],
        water_depth=10 if wet else None,dp=[0,0,0] if elastic else [.005,.006,.003],
        ds=[0,0,0] if elastic else [.03,.04,.015])


@pytest.mark.parametrize('loss',[0.,.02,.35])
def test_homogeneous_roots_match_analytic_complex_rayleigh(loss):
    p=SeabedProfile((),HalfSpace(200,400,1800,dp=loss,ds=loss))
    f=np.array([3.,20.]);expected=2*np.pi*f/(rayleigh(200,400)*np.sqrt(1-2j*loss))
    result=solve_continuum_modes(p,f,expected[:,None]*(1+1e-4))
    np.testing.assert_allclose(result.complex_wavenumber[:,0],expected,rtol=1e-9,atol=1e-12)
    assert result.accepted.all() and np.max(result.residual)<1e-10


def test_scalar_matches_hysteretic_modulus():
    p=SeabedProfile((),HalfSpace(200,400,1800));f=12.;loss=.04
    expected=2*np.pi*f/(rayleigh(200,400)*np.sqrt(1-2j*loss))
    result=solve_continuum_modes(p,[f],[expected*(1+1e-4)],damping=loss)
    assert abs(result.complex_wavenumber[0,0]/expected-1)<1e-9


@pytest.mark.parametrize('wet,elastic',[(False,False),(True,False),(False,True),(True,True)])
def test_layered_roots_satisfy_independent_state_equations(wet,elastic):
    p=reversal(wet,elastic);tlm=compute_modes(p,[8.,20.])
    result=verify_modes(tlm)
    assert np.array_equal(np.isfinite(tlm.velocity),result.accepted)
    for i,j in np.argwhere(result.accepted):
        Z,_=state_boundary(p,result.complex_wavenumber[i,j],2*np.pi*result.frequency[i])
        singular=svdvals(Z)
        assert singular[-1]/singular[0]<2e-8
    assert np.nanmax(result.relative_velocity_error)<1e-4


def test_shapes_obey_surface_water_loading_and_interface_continuity():
    p=reversal();tlm=compute_modes(p,[20.]);result=verify_modes(tlm)
    depths=np.array([0.,6-1e-9,6+1e-9,14-1e-9,14+1e-9,35.])
    shape=mode_shape(result,0,0,depths)
    assert np.max(np.sqrt(abs(shape.ux)**2+abs(shape.uz)**2))==pytest.approx(1.)
    assert shape.uz[0].real>=0 and abs(shape.uz[0].imag)<1e-10
    traction_scale=p.halfspace.density*p.halfspace.vs*2*np.pi*20
    assert abs(shape.txz[0])/traction_scale<1e-8
    k=shape.wavenumber;w=2*np.pi*20;q=np.sqrt(k*k-(w/p.water.sound_speed)**2+0j)
    pressure=p.water.density*w*w*np.tanh(q*p.water.depth)/q*shape.uz[0]
    assert abs(shape.tzz[0]+pressure)/traction_scale<1e-8
    for a,b in [(1,2),(3,4)]:
        for field in (shape.ux,shape.uz,shape.txz/traction_scale,shape.tzz/traction_scale):
            assert abs(field[a]-field[b])<2e-7


def test_shape_fields_satisfy_displacement_stress_equations():
    from _state_space_reference import _state
    p=reversal();result=verify_modes(compute_modes(p,[15.]))
    z=np.array([2-1e-5,2.,2+1e-5]);shape=mode_shape(result,0,0,z)
    w=2*np.pi*15;scale=p.halfspace.density*p.halfspace.vs*w
    Y=np.column_stack((shape.ux,shape.uz,shape.txz/scale,shape.tzz/scale))
    derivative=(Y[2]-Y[0])/(2e-5)
    expected=_state(p.layers[0],shape.wavenumber,w,scale,0)@Y[1]
    np.testing.assert_allclose(derivative,expected,rtol=2e-6,atol=1e-9)


def test_snapshot_uses_common_shape_scale_and_correct_attenuation():
    p=SeabedProfile((),HalfSpace(200,400,1800,dp=.02,ds=.02))
    result=verify_modes(compute_modes(p,[10.]));shape=mode_shape(result,0,0)
    wavelength=2*np.pi/shape.wavenumber.real;x=np.array([0.,wavelength,2*wavelength])
    ux,uz=displacement_snapshot(shape,x)
    np.testing.assert_allclose(uz[:,0],shape.uz.real)
    np.testing.assert_allclose(ux[:,0],shape.ux.real)
    np.testing.assert_allclose(uz[:,1],uz[:,0]*np.exp(-shape.wavenumber.imag*wavelength),atol=1e-12)
    assert ux.shape==uz.shape==(len(shape.depth),3)


def test_critical_layer_velocity_is_not_a_spurious_boundary_root():
    p=SeabedProfile((Layer(7.,200.,450.,1800.),),HalfSpace(350.,700.,1900.))
    for velocity in [200.,450.]:
        k=2*np.pi*13/velocity;G=_boundary(p,k,2*np.pi*13)
        assert np.isfinite(G).all()
        singular=svdvals(G)
        assert singular[-1]/singular[0]>1e-7


def test_water_acoustic_threshold_has_finite_limit():
    water=Water(10.);w=2*np.pi*20;scale=1800*200*w
    C,P=_water_terms(water,w/water.sound_speed,w,scale)
    assert C==pytest.approx(1.)
    assert P==pytest.approx(water.density*w*w*water.depth/scale)


def test_thick_layer_uses_bounded_propagation():
    p=SeabedProfile((Layer(10000.,200.,400.,1800.,dp=.02,ds=.02),),HalfSpace(350.,700.,1900.,dp=.02,ds=.02))
    w=2*np.pi*30;expected=w/(rayleigh(200,400)*np.sqrt(1-.04j))
    result=solve_continuum_modes(p,[30.],[expected*(1+1e-5)])
    assert abs(result.complex_wavenumber[0,0]/expected-1)<1e-8


def test_missing_slots_and_repeated_frequencies_preserve_order():
    p=SeabedProfile((),HalfSpace(200,400,1800));f=np.array([20.,5.,20.])
    k=2*np.pi*f/rayleigh(200,400);guesses=np.column_stack((k,np.full(3,np.nan)))
    result=solve_continuum_modes(p,f,guesses)
    assert result.accepted[:,0].all() and not result.accepted[:,1].any()
    assert np.isnan(result.velocity[:,1]).all()
    np.testing.assert_array_equal(result.complex_wavenumber[0],result.complex_wavenumber[2])
    np.testing.assert_array_equal(result.frequency,f)


def test_rejected_roots_cannot_produce_shapes_or_agreement():
    p=SeabedProfile((),HalfSpace(200,400,1800));guess=2*np.pi*10/100
    result=solve_continuum_modes(p,[10.],[guess],strict=False)
    assert not result.accepted.any() and not result.agreement.any() and np.isnan(result.velocity).all()
    with pytest.raises(ContinuumError):mode_shape(result,0,0)
    with pytest.raises(ContinuumError) as info:solve_continuum_modes(p,[10.],[guess])
    assert info.value.result is not None


def test_duplicate_roots_cannot_count_as_two_modes():
    p=SeabedProfile((),HalfSpace(200,400,1800));guess=2*np.pi*10/rayleigh(200,400)
    result=solve_continuum_modes(p,[10.],[guess,guess],strict=False)
    assert result.accepted.sum()==1
    assert 'Duplicate' in result.messages[0,1]


def test_cancellation_is_not_swallowed():
    p=SeabedProfile((),HalfSpace(200,400,1800))
    with pytest.raises(CalculationCancelled):
        solve_continuum_modes(p,[10.],[.3],control=RunControl(cancel=lambda:True))


@pytest.mark.parametrize('options',[{'residual_tolerance': 0},{'max_relative_shift': 1},{'branch_fraction': .5},{'max_evaluations': 1},{'max_unknowns': 2.5}])
def test_invalid_options(options):
    with pytest.raises(ValueError):ContinuumOptions(**options)


@pytest.mark.parametrize('frequencies,guesses',[([0.],[.3]),([10.],[-.3]),([10.],[np.inf]),([10.,20.],[.3])])
def test_invalid_root_inputs(frequencies,guesses):
    p=SeabedProfile((),HalfSpace(200,400,1800))
    with pytest.raises(ValueError):solve_continuum_modes(p,frequencies,guesses)



def test_plotting_uses_relative_components_and_same_modal_values(tmp_path):
    matplotlib=pytest.importorskip('matplotlib');matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from sripple.plotting import (
        plot_continuum_comparison,
        plot_displacement,
        plot_mode_shapes,
    )
    p=reversal();modal=compute_modes(p,[10.,20.]);reference=verify_modes(modal)
    shape=mode_shape(reference,1,0)
    figures=[]
    try:
        fig=plot_mode_shapes([shape]);figures.append(fig)
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(),abs(shape.uz))
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_xdata(),abs(shape.ux))
        fig,_x,ux,uz=plot_displacement(shape);figures.append(fig)
        assert np.isfinite(ux).all() and np.isfinite(uz).all()
        fig=plot_continuum_comparison(modal,reference);figures.append(fig)
        np.testing.assert_array_equal(fig.axes[0].lines[1].get_ydata(),reference.velocity[:,0])
        np.testing.assert_array_equal(fig.axes[1].lines[1].get_ydata(),reference.attenuation[:,0])
        for i,fig in enumerate(figures):fig.savefig(tmp_path/(str(i)+'.png'))
    finally:
        for fig in figures:plt.close(fig)
