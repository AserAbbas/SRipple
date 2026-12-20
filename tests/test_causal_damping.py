"""Analytical and end-to-end checks for optional causal constant-Q materials."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from sripple import (
    ElasticReferenceCache,
    MeshOptions,
    SeabedProfile,
    compute_modes,
    elastic_reference,
    load_result,
    save_result,
)
from sripple.continuum import solve_continuum_modes
from sripple.exact import synthetic_vertical_records, vertical_green
from sripple.love import compute_love_modes, love_mode_shape, sh_surface_green
from sripple.profile import complex_moduli, complex_speeds
from sripple.synthetics import synthetic_sensor_records


def profile(loss=.03,ref=20.):
    return SeabedProfile.from_arrays([], [200.], [400.], [1800.],dp=[loss],ds=[loss],
                                    damping_model='kjartansson',reference_frequency_hz=ref)

@pytest.mark.parametrize('loss',[0.,.005,.03,.2,.4])
@pytest.mark.parametrize('f',[2.,20.,200.])
def test_published_phase_velocity_attenuation_and_quality_factor(loss,f):
    p=profile(loss);m=p.at_frequency(f).halfspace
    gamma=np.arctan(2*loss)/np.pi
    _vp,vs=complex_speeds(m);k=2*np.pi*f/vs
    expected=200*(f/20)**gamma
    assert np.isclose(2*np.pi*f/k.real,expected,rtol=2e-14)
    assert np.isclose(k.imag,np.tan(np.pi*gamma/2)*2*np.pi*f/expected,rtol=3e-14,atol=1e-14)
    M,mu=complex_moduli(m)
    assert np.isclose(-mu.imag/mu.real,2*loss,rtol=2e-14,atol=1e-15)
    assert M.real>0 and mu.real>0 and (M-4*mu/3).imag<=0

@pytest.mark.parametrize('loss',[.01,.04,.15,.35])
def test_kramers_kronig_compliance_integral(loss):
    # Dimensionless positive/negative-frequency pairing removes the principal
    # value pole. The endpoint algebraic weight integrates 0..infinity without
    # imposing an artificial finite frequency band on the causal power law.
    beta=2*np.arctan(2*loss)/np.pi
    def integrand(u):
        if u==1:return 1-beta
        return (1-u**(2-2*beta))/(1-u*u)
    integral,_error=quad(integrand,0,1,weight='alg',wvar=(beta-1,0),epsabs=2e-11,epsrel=2e-11)
    mu=complex_moduli(profile(loss).at_frequency(13.).halfspace)[1];compliance=1/mu
    predicted=2/np.pi*compliance.imag*integral
    assert np.isclose(compliance.real,predicted,rtol=2e-10)

@pytest.mark.parametrize('kwargs',[{'damping_model': 'unknown'},{'damping_model': 'kjartansson'},
    {'damping_model': 'kjartansson','reference_frequency_hz': 0},{'damping_model': 'kjartansson','reference_frequency_hz': True},
    {'damping_model': 'kjartansson','reference_frequency_hz': np.nan}])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):SeabedProfile.from_arrays([], [200],[400],[1800],**kwargs)

@pytest.mark.parametrize('f',[None,0,-1,np.nan,np.inf,True])
def test_causal_frequency_required(f):
    with pytest.raises(ValueError):profile().at_frequency(f)

def test_default_profile_returns_itself_and_explicit_zero_overrides_fallback():
    p=SeabedProfile.from_arrays([], [200],[400],[1800])
    assert p.at_frequency(20,.03) is p
    q=profile(0).at_frequency(1.,.2)
    assert complex_speeds(q.halfspace)==(400.,200.)
    with pytest.raises(ValueError, match='damping_model'):
        replace(profile(),damping_model='kramers_kronig')

def test_causal_fallback_is_loss_ratio_and_explicit_material_wins():
    p=SeabedProfile.from_arrays([], [200],[400],[1800],damping_model='kjartansson',reference_frequency_hz=20)
    assert p.at_frequency(10,.03)==profile(.03).at_frequency(10)
    assert profile(.02).at_frequency(10,.1)==profile(.02).at_frequency(10,0)
    with pytest.raises(ValueError):p.at_frequency(20,.5)

def test_nonpassive_frequency_is_rejected():
    p=SeabedProfile.from_arrays([], [200],[400],[1800],dp=[.011],ds=[.03],
                               damping_model='kjartansson',reference_frequency_hz=10)
    p.at_frequency(10)
    with pytest.raises(ValueError,match='Causal material law'):p.at_frequency(1e12)

def test_homogeneous_green_functions_against_analytical_formulas():
    p=profile(.03);f=13.;w=2*np.pi*f;m=p.at_frequency(f).halfspace;vp,vs=complex_speeds(m);mu=m.density*vs*vs;k=np.array([.2,.5,1.])
    qp=np.sqrt(k*k-(w/vp)**2+0j);qs=np.sqrt(k*k-(w/vs)**2+0j)
    rayleigh=(2*k*k-(w/vs)**2)**2-4*k*k*qp*qs
    expected=-(w/vs)**2*qp/(mu*rayleigh)
    np.testing.assert_allclose(vertical_green(p,k,w),expected,rtol=2e-12,atol=0)
    np.testing.assert_allclose(sh_surface_green(p,k,w),1/(mu*qs),rtol=2e-13,atol=0)

def test_modes_and_continuum_match_analytical_rayleigh_power_law():
    p=profile(.03);f=np.array([10.,20.,40.]);ratio=brentq(lambda x:(2-x*x)**2-4*np.sqrt(1-x*x)*np.sqrt(1-x*x/4),.8,.99)
    expected=np.array([2*np.pi*fi/(ratio*complex_speeds(p.at_frequency(fi).halfspace)[1]) for fi in f])
    r=compute_modes(p,f,amplitudes=True,n_jobs=2)
    np.testing.assert_allclose(r.complex_wavenumber[:,0],expected,rtol=3e-6,atol=0)
    assert np.isfinite(r.halfspace_decay_ratio[:,0]).all()
    c=solve_continuum_modes(p,f,expected[:,None]*1.001)
    assert c.accepted.all()
    np.testing.assert_allclose(c.complex_wavenumber[:,0],expected,rtol=1e-8,atol=0)

def layered():
    return SeabedProfile.from_arrays([5],[150,300],[300,600],[1800,1900],dp=[.02,.03],ds=[.02,.03],
                                    damping_model='kjartansson',reference_frequency_hz=20)

def test_frequency_resolved_modal_assembly_and_cache():
    p=layered();f=np.array([10.,20.,10.]);mesh=MeshOptions(order=3,n_pml=25,pml_growth=1.4)
    batch=compute_modes(p,f,mesh,amplitudes=True)
    for i,fi in enumerate(f):
        explicit=compute_modes(p.at_frequency(fi),f,mesh,amplitudes=True)
        np.testing.assert_array_equal(batch.complex_wavenumber[i],explicit.complex_wavenumber[i])
        for c in batch.amplitude:np.testing.assert_array_equal(batch.amplitude[c][i],explicit.amplitude[c][i])
    cache=ElasticReferenceCache();ref=cache.get_or_build(p,f,mesh)
    cached=compute_modes(p,f,mesh,reference=ref)
    np.testing.assert_array_equal(cached.complex_wavenumber,batch.complex_wavenumber)
    assert cache.get_or_build(p,f,mesh) is ref
    altered=replace(p,reference_frequency_hz=30)
    with pytest.raises(ValueError):compute_modes(altered,f,mesh,reference=ref)

def test_causal_scalar_reference_cache_key_includes_fallback():
    p=replace(SeabedProfile.from_arrays([], [200],[400],[1800]),damping_model='kjartansson',reference_frequency_hz=20)
    f=[10.,20.];mesh=MeshOptions();ref=elastic_reference(p,f,mesh,damping=.03)
    a=compute_modes(p,f,mesh,damping=.03,reference=ref);b=compute_modes(p,f,mesh,damping=.03)
    np.testing.assert_array_equal(a.complex_wavenumber,b.complex_wavenumber)
    with pytest.raises(ValueError):compute_modes(p,f,mesh,damping=.04,reference=ref)

def test_love_roots_shapes_and_transverse_waveforms_use_frequency():
    p=layered();f=np.array([10.,20.]);r=compute_love_modes(p,f)
    for i,fi in enumerate(f):
        explicit=compute_love_modes(p.at_frequency(fi),[fi])
        np.testing.assert_array_equal(r.complex_wavenumber[i][np.isfinite(r.complex_wavenumber[i])],explicit.complex_wavenumber[0][np.isfinite(explicit.complex_wavenumber[0])])
    shape=love_mode_shape(r,frequency_index=1,mode_index=0)
    assert np.isfinite(shape.ut).all()
    a=synthetic_sensor_records(p,[20.],[10.,20.],components='ut',source_direction='transverse',damping=0,rtol=1e-3)
    b=synthetic_sensor_records(p.at_frequency(20),[20.],[10.,20.],components='ut',source_direction='transverse',damping=0,rtol=1e-3)
    np.testing.assert_array_equal(a['ut'],b['ut'])

def test_vertical_waveform_paths_and_profile_archive(tmp_path):
    p=layered();f=[10.,20.];r=[10.,20.]
    both=synthetic_sensor_records(p,f,r,components=('uz','ux'),damping=0,rtol=1e-3)
    for i,fi in enumerate(f):
        explicit=synthetic_sensor_records(p.at_frequency(fi),[fi],r,components=('uz','ux'),damping=0,rtol=1e-3)
        for c in both:np.testing.assert_array_equal(both[c][i],explicit[c][0])
    a=synthetic_vertical_records(p,[20.],r,damping=0,rtol=1e-3)
    b=synthetic_vertical_records(p.at_frequency(20),[20.],r,damping=0,rtol=1e-3)
    np.testing.assert_array_equal(a,b)
    result=compute_modes(p,[20.]);target=tmp_path/'causal.npz';save_result(result,target);restored=load_result(target)
    assert restored.profile==p
    import json
    with np.load(target,allow_pickle=False) as archive:
        assert json.loads(str(archive['manifest'].item()))['schema_version']==2
    np.testing.assert_array_equal(restored.complex_wavenumber,result.complex_wavenumber)
    assert restored.run_metadata['damping_model']=='kjartansson'
    assert restored.run_metadata['reference_frequency_hz']==20.



def test_automatic_checks_support_causal_materials():
    from sripple import compute_modes_auto
    p=profile(.03)
    result=compute_modes_auto(p,[10.,20.],amplitudes=False)
    assert result.diagnostics['accuracy']['converged']
    assert result.profile==p
    assert np.isfinite(result.halfspace_decay_ratio[:,0]).all()
    assert np.asarray(result.diagnostics['accuracy']['elastic_speed_upper_bound']).shape==(2,)
