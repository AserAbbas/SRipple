"""Independent accuracy and controller regressions for the automatic solver."""
import numpy as np
import pytest
from scipy.optimize import brentq

from sripple import (
    AccuracyError,
    AccuracyOptions,
    HalfSpace,
    MeshOptions,
    SeabedProfile,
    Water,
    compute_modes,
    compute_modes_auto,
)
from sripple.adaptive import _compare_modes
from sripple.tlm import MeshLimitError, ModalResult, _assemble


def rayleigh(vs, vp):
    def secular(c):
        return ((2 - c*c/(vs*vs))**2
                - 4*np.sqrt(1-c*c/(vp*vp))*np.sqrt(1-c*c/(vs*vs)))
    return brentq(secular, .05*vs, .999999*vs, xtol=1e-12*vs)


@pytest.mark.parametrize("vs,vp", [(200.,400.), (1.,2.), (200.,231.1)])
def test_auto_homogeneous_halfspace_matches_closed_form(vs, vp):
    p = SeabedProfile((), HalfSpace(vs, vp, 1800.))
    r = compute_modes_auto(p, [2.,20.])
    assert r.diagnostics['accuracy']['converged']
    assert np.allclose(r.velocity[:,0], rayleigh(vs,vp), rtol=1e-4)
    assert np.all(r.attenuation == 0)
    assert r.diagnostics['accuracy']['frequency_converged'].all()


# Deep-water interface equation, Carcione et al. (2018), Eq. 9, doi:10.1093/gji/ggy262.
def test_auto_deep_water_scholte_closed_form():
    vs,vp,rho,cw,rw=200.,1600.,1800.,1500.,1000.
    p=SeabedProfile((),HalfSpace(vs,vp,rho),Water(100.,cw,rw))
    def secular(c):
        return ((2-c*c/vs**2)**2 - 4*np.sqrt(1-c*c/vp**2)*np.sqrt(1-c*c/vs**2)
                + rw/rho*(c**4/vs**4)*np.sqrt(1-c*c/vp**2)/np.sqrt(1-c*c/cw**2))
    expected=brentq(secular,.1*vs,.99999*vs)
    r=compute_modes_auto(p,[20.])
    assert r.velocity[0,0] == pytest.approx(expected,rel=1e-4)
    assert np.all(np.isfinite(r.amplitude['p']))


def test_auxetic_model_not_cut_off_by_default_search():
    p=SeabedProfile.from_arrays([10.],[200.,200.],[231.1,231.1],[1800.,1800.])
    assert compute_modes(p,[10.],vmin_factor=.7).velocity.shape[1] == 0
    r=compute_modes(p,[10.])
    assert r.velocity[0,0] == pytest.approx(rayleigh(200.,231.1),rel=1e-4)


def test_default_upper_bound_handles_very_soft_material():
    p=SeabedProfile((),HalfSpace(.5,1.,1800.))
    r=compute_modes(p,[10.])
    assert 0 < r.velocity[0,0] < .5


def test_auto_damped_halfspace_matches_complex_rayleigh_root():
    p=SeabedProfile((),HalfSpace(200.,400.,1800.,dp=.03,ds=.03))
    r=compute_modes_auto(p,[20.])
    k=2*np.pi*20/(rayleigh(200.,400.)*np.sqrt(1-.06j))
    assert r.complex_wavenumber[0,0].real == pytest.approx(k.real,rel=1e-4)
    assert r.attenuation[0,0] == pytest.approx(k.imag,rel=1e-3)
    assert r.diagnostics['accuracy']['amplitudes_checked']


def test_auto_buried_reversal_and_sensor_amplitudes():
    p=SeabedProfile.from_arrays([6,8],[250,130,350],[1600,1520,1750],[1900,1700,1950],
                               water_depth=10,dp=[.02,.02,.01],ds=[.1,.3,.02])
    r=compute_modes_auto(p,[10.,30.])
    accuracy=r.diagnostics['accuracy']
    assert accuracy['converged'] and r.tracking_ok.all()
    assert 'combined' in accuracy['last_comparisons']
    assert {x['control'] for x in accuracy['history']} >= {'solid','water','halfspace_first','halfspace_depth','combined'}
    assert all(np.isfinite(v[np.isfinite(r.velocity)]).all() for v in r.amplitude.values())


def test_auto_many_thin_layers():
    p=SeabedProfile.from_arrays([.1]*20,[200.,250.]*10+[350.], [1600.]*21,[1800.]*21)
    r=compute_modes_auto(p,[2.,8.],amplitudes=False)
    assert r.diagnostics['accuracy']['converged'] and r.amplitude == {}
    assert np.isfinite(r.velocity).any(axis=1).all()


def test_tiny_positive_layers_are_not_omitted():
    from sripple.tlm import _element_sizes
    sizes,segment=_element_sizes([(1e-14,200.)],10.,MeshOptions(),1.,1.2)
    assert len(sizes)==1 and sizes[0]==1e-14 and segment[0]==0


def test_auto_geometric_and_frequency_scaling():
    def profile(scale):
        return SeabedProfile.from_arrays(np.array([5.,10.])*scale,[150.,300.,500.],
             [1550.,1650.,1800.],[1700.,1850.,1950.],water_depth=30*scale,ds=[.03,.02,.01])
    a=compute_modes_auto(profile(1),[8.],amplitudes=False)
    b=compute_modes_auto(profile(1000),[.008],amplitudes=False)
    assert a.velocity.shape==b.velocity.shape
    assert np.allclose(a.velocity,b.velocity,rtol=1e-4,equal_nan=True)
    assert np.allclose(a.attenuation,b.attenuation*1000,rtol=1e-3,equal_nan=True)


def test_mesh_limit_prevents_dense_system_allocation(monkeypatch):
    import sripple.tlm as tlm
    p=SeabedProfile.from_arrays([1.]*20,[200.]*20+[350.],[1600.]*21,[1800.]*21,water_depth=100)
    tlm._reference_integrals(5)  # permit small cached reference-element matrices
    zeros=np.zeros
    def guarded(shape,*args,**kw):
        if isinstance(shape,tuple) and len(shape)==2 and max(shape)>20:
            raise AssertionError('large matrix allocated before the mesh limit')
        return zeros(shape,*args,**kw)
    monkeypatch.setattr(np,'zeros',guarded)
    with pytest.raises(MeshLimitError):
        _assemble(p,20.,MeshOptions(max_dof=80))


def test_auto_initial_resource_limit_is_explicit():
    p=SeabedProfile.from_arrays([1.]*20,[200.]*20+[350.],[1600.]*21,[1800.]*21)
    with pytest.raises(AccuracyError,match='unknowns') as caught:
        compute_modes_auto(p,[10.],accuracy=AccuracyOptions(max_dof=80))
    assert caught.value.result is None


def test_solver_budget_never_accepts_an_unchecked_result():
    p=SeabedProfile((),HalfSpace(200.,400.,1800.))
    with pytest.raises(AccuracyError,match='budget') as caught:
        compute_modes_auto(p,[20.],accuracy=AccuracyOptions(max_solver_calls=1))
    assert caught.value.result is not None
    r=compute_modes_auto(p,[20.],accuracy=AccuracyOptions(max_solver_calls=1),strict=False)
    assert not r.diagnostics['accuracy']['converged']
    assert not r.diagnostics['accuracy']['frequency_converged'].any()
    assert r.diagnostics['accuracy']['solver_calls']==1


def test_comparison_rejects_new_modes_and_unstable_amplitudes():
    p=SeabedProfile((),HalfSpace(200.,400.,1800.))
    def result(v,amp):
        return ModalResult(np.array([20.]),np.array([v]),{'uz':np.array([amp])},p,
                           attenuation=np.zeros((1,len(v))),tracking_ok=np.ones((1,len(v)),bool))
    a=result([180.],[1.])
    extra=result([180.,190.],[1.,.2])
    assert not _compare_modes(a,extra,AccuracyOptions(),True)['frequency_ok'][0]
    changed=result([180.],[1.1])
    assert not _compare_modes(a,changed,AccuracyOptions(),True)['frequency_ok'][0]
    assert _compare_modes(a,changed,AccuracyOptions(),False)['frequency_ok'][0]


@pytest.mark.parametrize('kwargs',[{'velocity_rtol':0},{'max_dof':0},{'max_refinements':1.5},
                                    {'max_distance':-1},{'amplitude_floor':1.1}])
def test_accuracy_option_validation(kwargs):
    with pytest.raises(ValueError):AccuracyOptions(**kwargs)


def test_halfspace_growth_refinement_keeps_depth():
    from sripple.adaptive import _variants
    mesh=MeshOptions(water_elements_per_wavelength=3.)
    fine=_variants(mesh,False)['halfspace_growth']
    physical_depth=lambda opt:sum(opt.pml_first_length*opt.pml_growth**j for j in range(opt.n_pml))
    assert fine.pml_growth < mesh.pml_growth
    assert physical_depth(fine) >= physical_depth(mesh)*(1-1e-12)
    shorter=MeshOptions(pml_first_length=fine.pml_first_length,pml_growth=fine.pml_growth,n_pml=fine.n_pml-1)
    assert physical_depth(shorter)<physical_depth(mesh)


def test_auto_near_cutoff_modes_against_independent_continuum():
    from _reference import continuum_root
    p=SeabedProfile.from_arrays([5,3],[250,150,350],[496.31,297.79,694.83],[1800]*3,
                                dp=[.01,.02,.005],ds=[.025,.04,.01])
    r=compute_modes_auto(p,[10.],amplitudes=False)
    assert r.diagnostics['accuracy']['converged']
    assert any(c['control']=='halfspace_growth' for c in r.diagnostics['accuracy']['history'])
    for k in r.complex_wavenumber[0]:
        exact=continuum_root(p,k,2*np.pi*10,max_shift=5e-3)
        assert abs(k.real/exact.real-1)<1e-4
        assert abs(k.imag/exact.imag-1)<1e-3


def test_mesh_options_preserve_existing_positional_arguments():
    mesh=MeshOptions(5,3.,20,1.,"graded",None)
    assert mesh.water_mesh=="graded" and mesh.pml_growth==1.5   # 0.1.10 default (2 before)
