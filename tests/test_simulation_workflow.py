"""Independent physical and transform checks for surface multi-sensor records."""
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import j1
import sripple as pm
from sripple import synthetics as sy
from _state_space_reference import boundary
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
import simulation_helpers as sim
import notebook_helpers as ui


def model(wet=False,layered=False,*,loss=None):
    return pm.SeabedProfile((pm.Layer(2,180,380,1750),) if layered else (),
        pm.HalfSpace(200,400,1800,dp=loss,ds=loss),pm.Water(10) if wet else None)


@pytest.mark.parametrize('wet',[False,True])
@pytest.mark.parametrize('layered',[False,True])
def test_surface_response_independent_first_order_state_equations(wet,layered):
    p=model(wet,layered);w=2*np.pi*5;k=np.array([.01,.09,.18,.4,1.])
    gx,gz,gp=sy._surface_response(p,k,w,.02)
    expected=[]
    for q in k:
        Z,scale=boundary(p,q,w,.02);expected.append(np.linalg.solve(Z,[0,-1])/scale)
    expected=np.array(expected)
    np.testing.assert_allclose(gx,expected[:,0],rtol=2e-10,atol=1e-21)
    np.testing.assert_allclose(gz,expected[:,1],rtol=2e-10,atol=1e-21)
    if wet:
        q=np.sqrt(k*k-(w/p.water.sound_speed)**2+0j)
        expected_p=p.water.density*w*w*np.tanh(q*p.water.depth)/q*expected[:,1]
        np.testing.assert_allclose(gp,expected_p,rtol=2e-10,atol=1e-16)
    else:np.testing.assert_array_equal(gp,0.)


def test_radial_angular_transform_sign_and_pressure_tail_transform():
    for x in (.1,1.,8.):
        angular=quad(lambda theta:np.cos(theta)*np.sin(x*np.cos(theta)),0,2*np.pi,epsabs=1e-12)[0]/(2*np.pi)
        assert angular==pytest.approx(j1(x),rel=1e-12)
    for z in (1.,10.,40.,50.,1000.):
        reference=quad(lambda u:np.exp(-u)/np.sqrt(z*z+u*u),0,np.inf,epsabs=1e-13)[0]
        assert sy._pressure_transform(np.array([z]))[0]==pytest.approx(reference,rel=3e-11)


@pytest.mark.parametrize('wet',[False,True])
def test_integrated_vertical_matches_established_solver_and_duplicate_rows(wet):
    p=model(wet);r=[10,20,30]
    old,checks=pm.synthetic_vertical_records(p,[5.],r,damping=.02,rtol=1e-5,return_info=True)
    new,info=pm.synthetic_sensor_records(p,[5.,5.],r,damping=.02,components=('uz','ux','exx'),rtol=1e-5,return_info=True)
    np.testing.assert_allclose(new['uz'][0],old[0],rtol=3e-5,atol=1e-18)
    for values in new.values():np.testing.assert_array_equal(values[0],values[1])
    assert all(row['range_converged'] and row['step_converged'] for row in info)
    info[0]['components'].append('mutation')
    assert 'mutation' not in info[1]['components']
    default=pm.synthetic_sensor_records(p,[5.],r,damping=.02,rtol=1e-5)
    np.testing.assert_array_equal(default['uz'],old)


def test_point_strain_is_spatial_derivative_of_radial_displacement():
    r=20.;h=.01
    data=pm.synthetic_sensor_records(model(True),[5.],[r-h,r,r+h],damping=.02,components=('ux','exx'),rtol=1e-6)
    numerical=(data['ux'][0,2]-data['ux'][0,0])/(2*h)
    assert data['exx'][0,1]==pytest.approx(numerical,rel=3e-5)


def test_sample_limit_and_cooperative_cancellation():
    for component in ('uz','ux'):
        with pytest.raises(RuntimeError,match='sample|grid'):
            pm.synthetic_sensor_records(model(),[5],[20],damping=.02,components=component,max_samples=32)
    from sripple import CalculationCancelled,RunControl
    events=[]
    def progress(event):events.append(event['phase'])
    with pytest.raises(CalculationCancelled):
        pm.synthetic_sensor_records(model(),[5],[20],damping=.02,components='ux',
            control=RunControl(progress=progress,cancel=lambda:'wavenumber_chunk' in events))
    assert 'wavenumber_chunk' in events


@pytest.mark.parametrize('kind',pm.SOURCE_KINDS)
def test_actual_previewed_force_is_exactly_synthesized(kind):
    s=pm.prepare_source(kind,custom=lambda t:np.exp(-((t-.25)/.08)**2)*np.sin(2*np.pi*8*t))
    t,traces,spectra=pm.synthesize_source_records(np.ones((len(s.active_frequencies),1)),s.active_frequencies,s)
    np.testing.assert_allclose(traces[:,0],s.force,rtol=0,atol=5e-16)
    assert abs(s.force.max())<=1.00000001 and np.max(abs(s.force))==pytest.approx(1.)
    assert abs(np.mean(s.force))<1e-15 and s.spectrum[0]==0 and s.spectrum[-1]==0
    assert np.all(s.spectrum[s.frequency>24]==0)
    assert not s.force.flags.writeable


def test_sinusoid_analytic_derivatives_force_scaling_and_delay():
    s=pm.prepare_source('sinusoid',frequency=8,peak_force=3)
    f=s.active_frequencies;H=np.ones((len(f),1));w=2*np.pi*8
    for order in (0,1,2):
        _,traces,_=pm.synthesize_source_records(H,f,s,derivative_order=order)
        expected=3*w**order*np.sin(w*(s.time-.25)+order*np.pi/2)/np.max(abs(np.sin(w*(s.time-.25))))
        np.testing.assert_allclose(traces[:,0],expected,atol=2e-10,rtol=1e-12)
    r=pm.prepare_source('ricker',record_duration=2,sample_interval=.001,max_frequency=40,
        taper_fraction=0,amplitude_floor=0,center_time=.5,frequency=8)
    f=r.active_frequencies
    analytic=(2/np.sqrt(np.pi))*f*f/8**3*np.exp(-(f/8)**2)*np.exp(2j*np.pi*f*.5)
    np.testing.assert_allclose(r.spectrum[r.active],analytic,atol=2e-16,rtol=1e-10)


@pytest.mark.parametrize('kwargs',[
    dict(kind='sinusoid',frequency=8.1),dict(custom_periodic='False'),
    dict(sample_interval=.006),dict(max_frequency=100),dict(kind='unknown'),
    dict(kind='custom',custom=lambda t:np.zeros_like(t)),
    dict(kind='custom',custom=lambda t:np.ones(3)),
    dict(kind='custom',custom=lambda t:np.full_like(t,np.nan)),
    dict(kind='custom',custom=lambda t:np.ones_like(t)*1j),
    dict(kind='ormsby',ormsby_corners=(2,4,3,14))])
def test_invalid_sources_fail_before_any_wavefield_solve(kwargs):
    with pytest.raises(ValueError):pm.prepare_source(**kwargs)


def test_finite_gauge_and_cache_reuse_for_velocity_and_changed_source(tmp_path,monkeypatch):
    p=model(True,loss=.02);cache=sim.ResponseCache();s=pm.prepare_source('sinusoid',frequency=8)
    groups=[dict(label='gauge',type='inline_strain',x_m=[10,20,30],gauge_length_m=2.)]
    result=sim.run_simulation(p,groups,s,cache=cache)
    assert result['solved_frequencies']==1
    assert '0' in result['integration_checks'][0]['observable_changes']['tail_range']
    direct=pm.synthetic_sensor_records(p,[8],[9,11,19,21,29,31],components='ux',rtol=1e-5)['ux']
    np.testing.assert_allclose(result['groups'][0]['transfer'],(direct[:,1::2]-direct[:,::2])/2,rtol=3e-4)
    original=pm.synthetic_sensor_records
    def forbidden(*args,**kwargs):raise AssertionError('Mechanical integration repeated')
    monkeypatch.setattr(pm,'synthetic_sensor_records',forbidden)
    second=pm.prepare_source('sinusoid',frequency=8,center_time=.5,peak_force=2.)
    groups[0].update(type='strain_rate',label='Rate')
    reused=sim.run_simulation(p,groups,second,cache=cache)
    assert reused['solved_frequencies']==0 and reused['reused_frequencies']==1
    np.testing.assert_array_equal(reused['groups'][0]['transfer'],result['groups'][0]['transfer'])
    np.testing.assert_allclose(reused['groups'][0]['spectra'],
        result['groups'][0]['spectra']*2*(-2j*np.pi*8),rtol=1e-12)
    metadata=sim.export_simulation(reused,tmp_path)
    assert metadata['receiver_groups'][0]['unit']=='1/s'
    with np.load(tmp_path/'simulation_records.npz',allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['group_0_traces'],reused['groups'][0]['traces'])
    with pytest.raises(FileExistsError):sim.export_simulation(reused,tmp_path)
    monkeypatch.setattr(pm,'synthetic_sensor_records',original)
    sim.tighter_check(result)


def test_receiver_validation_and_profile_panels():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for group in [dict(type='pressure',x_m=[20]),dict(type='vertical_displacement',x_m=[0]),
                  dict(type='inline_strain',x_m=[1],gauge_length_m=2),dict(type='transverse_velocity',x_m=[20])]:
        with pytest.raises(ValueError):sim.receiver_groups(model(),[group])
    for density in (False,True):
        fig=ui.plot_profile_panels(model(),include_density=density)
        assert len(fig.axes)==(5 if density else 4);plt.close(fig)


def test_single_frequency_image_displays_array_power_instead_of_empty_mesh(monkeypatch):
    monkeypatch.setattr(ui,"notice",lambda *args,**kwargs:None)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r=np.arange(20.,40.1,2.);frequency=8.;speed=200.
    group=dict(label='Sine',component='uz',gauge_length_m=None,offset_m=r,
        spectra=np.exp(2j*np.pi*frequency*r[None,:]/speed))
    fig,data=sim.plot_dispersion(group,[frequency],velocity_min=100,velocity_max=400,velocity_step=1)
    assert data['raw_picks_m_s'][0]==pytest.approx(speed)
    assert np.isnan(data['picks_m_s'][0]) and not data['pick_usable'][0]
    assert data['aperture_wavelengths'][0]==pytest.approx(.8)
    assert 'Trial phase speed' in fig.axes[0].get_xlabel()
    assert fig.axes[0].lines[0].get_ydata().max()==pytest.approx(1.)
    plt.close(fig)
