"""Independent SH/Love and transverse point-force verification."""
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.integrate import quad
import sripple as pm
from sripple.love import _surface_state,_elastic_phase,_elastic_roots
from sripple.synthetics import _TransverseKernel
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
import simulation_helpers as sim


def profile(wet=False,loss=None):
    kw={} if loss is None else dict(dp=loss,ds=loss)
    return pm.SeabedProfile((pm.Layer(10,200,400,1800,**kw),),pm.HalfSpace(400,800,2000,**kw),pm.Water(10) if wet else None)


def independent_mu(material,damping):
    if material.ds is not None:return material.density*material.vs**2*(1-2j*material.ds)
    return material.density*material.vs**2*(1-2j*damping)


def independent_sh(p,k,w,damping,return_traction=False):
    hs=p.halfspace;mu=independent_mu(hs,damping);q=np.sqrt(k*k-hs.density*w*w/mu+0j)
    if abs(q.real)<=1e-12*abs(q) and q.imag>0:q=-q
    scale=hs.density*hs.vs*w;state=np.array([1,-mu*q/scale],complex)
    for layer in reversed(p.layers):
        shear=independent_mu(layer,damping)
        A=np.array([[0,scale/shear],[(shear*k*k-layer.density*w*w)/scale,0]],complex)
        state=expm(-A*layer.thickness)@state
    return state[1] if return_traction else -state[0]/(scale*state[1])


@pytest.mark.parametrize('wet',[False,True])
@pytest.mark.parametrize('damping',[0.,.02])
def test_sh_response_independent_first_order_matrix_exponential(wet,damping):
    p=profile(wet);w=2*np.pi*8;k=np.array([.01,.09,.2,.4,.7])
    got=pm.sh_surface_green(p,k,w,damping=damping)
    expected=np.array([independent_sh(p,q,w,damping) for q in k])
    np.testing.assert_allclose(got,expected,rtol=3e-11,atol=1e-20)


@pytest.mark.parametrize('loss',[None,.02])
def test_single_layer_love_equation_and_surface_residue(loss):
    p=profile(loss=loss);r=pm.compute_love_modes(p,[5.,10.,20.,40.],damping=.015)
    assert r.accepted.sum()==8 and np.nanmax(r.residual)<1e-8
    m=p.layers[0];hs=p.halfspace
    mu=independent_mu(m,.015);muh=independent_mu(hs,.015)
    for i,f in enumerate(r.frequency):
        w=2*np.pi*f
        for j in np.flatnonzero(r.accepted[i]):
            k=r.complex_wavenumber[i,j]
            alpha=np.sqrt(m.density*w*w/mu-k*k+0j);gamma=np.sqrt(k*k-hs.density*w*w/muh+0j)
            A=mu*alpha*np.sin(alpha*m.thickness);B=muh*gamma*np.cos(alpha*m.thickness)
            assert abs(A-B)/max(abs(A),abs(B))<1e-8
            circle=abs(k)*1e-5*np.exp(2j*np.pi*np.arange(48)/48)
            residue=np.mean([independent_sh(p,k+d,w,.015)*d for d in circle])
            assert r.amplitude['ut'][i,j]==pytest.approx(abs(k*residue),rel=8e-5)
    assert np.all(r.attenuation[r.accepted]>0)


@pytest.mark.parametrize('layers',[
    (pm.Layer(10,200,400,1800),),
    (pm.Layer(3,350,700,1900),pm.Layer(10,180,400,1800)),
    (pm.Layer(10,600,1200,2100),pm.Layer(5,180,400,1800)),
    (pm.Layer(4,230,500,1800),pm.Layer(6,160,360,1750),pm.Layer(3,300,650,1900))])
def test_elastic_love_velocities_and_counts_against_disba(layers):
    from disba import PhaseDispersion
    p=pm.SeabedProfile(layers,pm.HalfSpace(450,900,2100))
    # disba raises when the fundamental disappears; its cross-comparison uses
    # the guided band. A separate matrix-exponential test covers the cutoff.
    frequencies=np.array([12.,25.]) if layers[0].vs>450 else np.array([4.,12.,25.])
    r=pm.compute_love_modes(p,frequencies)
    materials=layers+(p.halfspace,)
    reference=PhaseDispersion(np.r_[[m.thickness for m in layers],0.]/1000,
        np.array([m.vp for m in materials])/1000,np.array([m.vs for m in materials])/1000,
        np.array([m.density for m in materials])/1000,dc=.0001)
    for j in range(r.velocity.shape[1]+1):
        curve=reference(1/frequencies[::-1],mode=j,wave='love')
        expected=np.full(len(frequencies),np.nan)
        for period,velocity in zip(curve.period,curve.velocity):expected[np.argmin(abs(1/frequencies-period))]=velocity*1000
        if j==r.velocity.shape[1]:assert not np.isfinite(expected).any()
        else:
            assert np.array_equal(np.isfinite(expected),r.accepted[:,j])
            np.testing.assert_allclose(r.velocity[r.accepted[:,j],j],expected[r.accepted[:,j]],rtol=3e-5)


def test_inviscid_water_and_p_damping_do_not_change_love_modes():
    dry=profile(loss=.02);wet=pm.SeabedProfile(dry.layers,dry.halfspace,pm.Water(25,1480,1025))
    a=pm.compute_love_modes(dry,[8.,20.]);b=pm.compute_love_modes(wet,[8.,20.])
    np.testing.assert_array_equal(a.complex_wavenumber,b.complex_wavenumber)
    changed=pm.SeabedProfile((pm.Layer(10,200,400,1800,dp=.08,ds=.02),),pm.HalfSpace(400,800,2000,dp=.07,ds=.02))
    c=pm.compute_love_modes(changed,[8.,20.])
    np.testing.assert_array_equal(a.complex_wavenumber,c.complex_wavenumber)


def test_no_trapped_love_modes_still_allows_transverse_sh_response():
    p=pm.SeabedProfile((),pm.HalfSpace(200,400,1800))
    r=pm.compute_love_modes(p,[2.,10.])
    assert r.velocity.shape==(2,0) and r.diagnostics['accuracy']['converged']
    speed,rank=r.predominant();assert np.isnan(speed).all() and np.isnan(rank).all()
    data,info=pm.synthetic_sensor_records(p,[5.],[20.,30.],damping=.02,components='ut',source_direction='transverse',return_info=True)
    assert np.all(abs(data['ut'])>0) and info[0]['step_converged']
    fast=pm.SeabedProfile((pm.Layer(10,500,1000,2000),),pm.HalfSpace(400,800,2000))
    assert pm.compute_love_modes(fast,[2.,10.]).velocity.shape==(2,0)


def test_love_repeated_frequencies_shapes_and_depth_boundary_conditions():
    p=profile(loss=.02);r=pm.compute_love_modes(p,[20.,8.,20.])
    np.testing.assert_array_equal(r.complex_wavenumber[0],r.complex_wavenumber[2])
    assert r.run_metadata['unique_frequency_count']==2
    shape=pm.love_mode_shape(r,max_depth=40,points=801)
    assert max(abs(shape.ut))==pytest.approx(1.) and np.isfinite(shape.ut).all()
    assert abs(shape.traction[0])/(p.layers[0].density*p.layers[0].vs*2*np.pi*20)<1e-8
    j=np.flatnonzero(shape.depth>=10)
    q=np.sqrt(shape.wavenumber**2-p.halfspace.density*(2*np.pi*20)**2/independent_mu(p.halfspace,0))
    np.testing.assert_allclose(shape.ut[j[-1]]/shape.ut[j[0]],np.exp(-q*(shape.depth[j[-1]]-shape.depth[j[0]])),rtol=2e-12)


def test_transverse_angular_projectors_and_static_cerruti_limit():
    from scipy.special import j0,j1
    for x in (.01,1.,5.):
        longitudinal=quad(lambda t:np.sin(t)**2*np.cos(x*np.cos(t)),0,2*np.pi,epsabs=1e-12)[0]/(2*np.pi)
        transverse=quad(lambda t:np.cos(t)**2*np.cos(x*np.cos(t)),0,2*np.pi,epsabs=1e-12)[0]/(2*np.pi)
        assert longitudinal==pytest.approx(j1(x)/x,rel=1e-11)
        assert transverse==pytest.approx(j0(x)-j1(x)/x,rel=1e-11)
    p=pm.SeabedProfile((),pm.HalfSpace(200,400,1800));damping=.02
    data=pm.synthetic_sensor_records(p,[.5],[1.],source_direction='transverse',damping=.02,components='ut',max_samples=4000000)['ut'][0,0]
    mu=independent_mu(p.halfspace,damping);beta=(200/400)**2
    static=1/(4*np.pi*mu*(1-beta))
    assert (data/static).real==pytest.approx(1.,abs=.001)
    assert abs((data/static).imag)<.04


def test_transverse_tighter_range_checks_and_vertical_legacy_path():
    p=profile(True,loss=.02);r=[20.,40.,60.]
    a=pm.synthetic_sensor_records(p,[5.],r,source_direction='transverse',components='ut',rtol=1e-4)['ut']
    b,info=pm.synthetic_sensor_records(p,[5.],r,source_direction='transverse',components='ut',rtol=1e-5,return_info=True)
    np.testing.assert_allclose(a,b['ut'],rtol=4e-4)
    old=pm.synthetic_vertical_records(p,[5.],r,rtol=1e-4)
    new=pm.synthetic_sensor_records(p,[5.],r,rtol=1e-4)['uz']
    np.testing.assert_array_equal(old,new)
    assert info[0]['source_direction']=='transverse'


def test_transverse_source_sensor_validation_cache_derivatives_and_exports(tmp_path):
    p=profile(True,loss=.02);s=pm.prepare_source('sinusoid',frequency=8);cache=sim.ResponseCache()
    groups=[dict(label='Transverse',type='transverse_displacement',x_m=[-30,-20,20,30])]
    with pytest.raises(ValueError):sim.run_simulation(p,groups,s)
    a=sim.run_simulation(p,groups,s,source_direction='transverse',cache=cache)
    np.testing.assert_array_equal(a['groups'][0]['traces'][:,0],a['groups'][0]['traces'][:,-1])
    groups[0]['type']='transverse_velocity'
    b=sim.run_simulation(p,groups,s,source_direction='transverse',cache=cache)
    assert b['solved_frequencies']==0
    np.testing.assert_allclose(b['groups'][0]['spectra'],a['groups'][0]['spectra']*(-2j*np.pi*8),rtol=1e-13)
    metadata=sim.export_simulation(b,tmp_path)
    assert metadata['source_direction']=='transverse' and 'SH plus P-SV' in metadata['physics']
    sim.tighter_check(a)
    with pytest.raises(ValueError):pm.synthetic_sensor_records(p,[5],[20],components='ut')
    with pytest.raises(ValueError):pm.synthetic_sensor_records(p,[5],[20],source_direction='transverse')


def test_love_limits_errors_cancellation_and_failed_root_visibility(monkeypatch):
    from sripple import love
    p=profile()
    with pytest.raises(ValueError):pm.LoveOptions(phase_step=np.pi)
    with pytest.raises(pm.LoveError):pm.compute_love_modes(p,[40.],options=pm.LoveOptions(max_modes=1))
    with pytest.raises(pm.LoveError):pm.compute_love_modes(p,[40.],options=pm.LoveOptions(max_phase_steps=1))
    with pytest.raises(pm.CalculationCancelled):pm.compute_love_modes(p,[10.],control=pm.RunControl(cancel=lambda:True))
    def fail(*args,**kwargs):raise pm.LoveError('forced continuation failure')
    monkeypatch.setattr(love,'_continue_roots',fail)
    r=pm.compute_love_modes(p,[10.],strict=False)
    assert not r.accepted.any() and np.isnan(r.velocity).all() and not r.diagnostics['accuracy']['converged']
    with pytest.raises(pm.LoveError) as error:pm.compute_love_modes(p,[10.])
    assert error.value.result is not None

def test_elastic_halfspace_sh_uses_outgoing_radiation_limit():
    p=pm.SeabedProfile((),pm.HalfSpace(200,400,1800));w=2*np.pi*5;k=w/400
    g=pm.sh_surface_green(p,[k],w)[0]
    expected=1j/(1800*200**2*np.sqrt((w/200)**2-k*k))
    assert g==pytest.approx(expected,rel=1e-13)


def test_love_plots_share_selected_rank_and_export_roundtrip(tmp_path,monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import notebook_helpers as ui
    from sripple.plotting import plot_love_modes,plot_love_shapes
    monkeypatch.setattr(ui,'notice',lambda *args,**kwargs:None)
    result=pm.compute_love_modes(profile(loss=.02),[5.,10.,20.])
    fig=plot_love_modes(result)
    speed,rank=result.predominant();atten=np.array([result.attenuation[i,int(j)] for i,j in enumerate(rank)])
    np.testing.assert_array_equal(fig.axes[0].lines[-1].get_ydata(),speed)
    np.testing.assert_array_equal(fig.axes[1].lines[-1].get_ydata(),atten)
    plt.close(fig)
    payload=ui.export_love(result,tmp_path)
    assert payload['run_metadata']['version']==pm.__version__
    with np.load(tmp_path/'love_modes.npz',allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['complex_wavenumber'],result.complex_wavenumber)
        assert saved['messages'].dtype.kind=='U'
    with pytest.raises(FileExistsError):ui.export_love(result,tmp_path)
    shape=pm.love_mode_shape(result,frequency_index=1)
    fig=plot_love_shapes([shape]);assert all(ax.yaxis_inverted() for ax in fig.axes);plt.close(fig)
    for kwargs in [dict(mode_index=-1),dict(frequency_index=-1),dict(mode_index=2.5),dict(max_depth=2.)]:
        with pytest.raises(ValueError):pm.love_mode_shape(result,**kwargs)


def test_single_frequency_and_absent_love_modes_plot_without_empty_mesh():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sripple.plotting import plot_love_modes
    single=pm.compute_love_modes(profile(loss=.02),[20.])
    fig=plot_love_modes(single);assert len(fig.axes[2].patches)==single.velocity.shape[1];plt.close(fig)
    empty=pm.compute_love_modes(pm.SeabedProfile((),pm.HalfSpace(200,400,1800)),[5.])
    fig=plot_love_modes(empty);assert 'No trapped Love' in fig.axes[0].texts[0].get_text();plt.close(fig)

def test_fast_cap_cutoff_count_against_independent_boundary_equation():
    from scipy.optimize import brentq
    p=pm.SeabedProfile((pm.Layer(10,600,1200,2100),pm.Layer(5,180,400,1800)),pm.HalfSpace(450,900,2100))
    frequencies=[4.,12.,25.];result=pm.compute_love_modes(p,frequencies)
    for i,f in enumerate(frequencies):
        w=2*np.pi*f;grid=np.linspace(w/450,w/180,1201)
        def traction(k):return independent_sh(p,k,w,0,return_traction=True).real
        values=np.array([traction(k) for k in grid]);idx=np.flatnonzero(values[:-1]*values[1:]<0)
        roots=np.array([brentq(traction,grid[j],grid[j+1],xtol=1e-14) for j in idx])[::-1]
        assert len(roots)==int(result.accepted[i].sum())
        np.testing.assert_allclose(result.elastic_wavenumber[i,result.accepted[i]],roots,rtol=1e-10)
    assert result.accepted[0].sum()==0 and result.accepted[-1].sum()>0
