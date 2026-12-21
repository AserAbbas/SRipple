"""Depth-dependent Green functions, reference and interface regressions."""
import json

import numpy as np
import pytest
from scipy.linalg import expm

import sripple as sr
from sripple import depth
from sripple.notebook import simulation as sim

h = sr.HalfSpace(320.,660.,1950.,.02,.02)
l = sr.Layer(5.,160.,340.,1750.,.02,.02)
a = sr.SeabedProfile((l,),h)
b = sr.SeabedProfile((l,),h,sr.Water(15))
solve = sr.synthetic_sensor_records

def independent(profile, f, q, zs, zr):
    # Assemble interface equations from Hooke's law using [ux,uz,txz,tzz].
    # Independent of the production wave-vector and reflection code.
    w=2*np.pi*f
    prof=profile.at_frequency(f)
    layers=(*prof.layers,prof.halfspace)
    edges=np.cumsum([m.thickness for m in prof.layers])
    nodes=np.unique(np.r_[0.,edges,zs,zr])
    N=len(nodes)
    scale=1.e8
    def state(m):
        vp,vs=sr.profile.complex_speeds(m)
        mu=vs**2*m.density
        M=vp**2*m.density
        lam=M-2*mu
        d=m.density*w*w
        return np.array([[0,-1j*q,scale/mu,0],[-1j*q*lam/M,0,0,scale/M],
          [((M-lam**2/M)*q**2-d)/scale,0,0,-1j*q*lam/M],
          [0,-d/scale,-1j*q,0]],complex)
    mat=np.zeros((4*N,4*N),complex)
    rhs=np.zeros((4*N,2),complex)
    mat[:2,2:4]=np.eye(2)
    if prof.water:
        nu=np.sqrt(q*q-(w/prof.water.sound_speed)**2+0j)
        mat[1,1]=prof.water.density*w**2*np.tanh(nu*prof.water.depth)/nu/scale
    rhs[:2]=-np.eye(2) if zs==0 else 0
    for i,x in enumerate(nodes[1:]):
        row=2+4*i
        mat[row:row+4,4*i:4*i+4]=-expm(state(layers[np.searchsorted(edges,x)])*(x-nodes[i]))
        mat[row:row+4,4*i+4:4*i+8]=np.eye(4)
        if x==zs:rhs[row+2:row+4]=-np.eye(2)
    ev,U=np.linalg.eig(state(prof.halfspace))
    mat[-2:,-4:]=np.linalg.inv(U)[ev.real>0]
    j=4*np.searchsorted(nodes,zr)
    return np.linalg.solve(mat,rhs)[j:j+2]/scale


@pytest.mark.parametrize('law',sr.DAMPING_MODELS)
@pytest.mark.parametrize('wet',[False, True])
def test_interface_system(wet,law):
    p=sr.SeabedProfile((l,),h,b.water if wet else None,damping_model=law, reference_frequency_hz=20)
    for f in [6.,20.,55.]:
        for zs in [0.,2.,5.,9.]:
            for q in [.03,.22,.63,1.2]:
                z=np.array([0.,3.,5.,7.,10.])
                expected=np.array([independent(p,f,q,zs,j) for j in z])
                for di,d in enumerate(['radial','vertical']):
                    got=np.array([[gx[0],gz[0]] for gx,gz,_,_ in depth._field(
                        p.at_frequency(f),np.array([q+0j]),2*np.pi*f,0,zs,z,d,False)])
                    assert np.max(abs(got-expected[:,:,di])) < 2.e-9*np.max(abs(expected))

def test_spherical_tensor():
 # Deep in a lossy half-space the reflected field is negligible.
 m=sr.HalfSpace(220.,450.,1800.,.08,.08)
 prof=sr.SeabedProfile((),m)
 f=40.;w=2*np.pi*f
 vp,vs=sr.profile.complex_speeds(m)
 ks,kp=w/vs,w/vp
 r=np.array([0.,2.,5.,10.]); dz=np.array([3.,-3.,0.,6.])
 R=np.hypot(r,dz)
 def phi(k):
  v=np.exp(1j*k*R)/(4*np.pi*R)
  return v,v*(1j*k-1/R),v*(-k*k-2j*k/R+2/R**2)
 S,sg,ss=phi(ks);_,pg,pp=phi(kp)
 A=(S+(sg-pg)/R/ks**2)/(m.density*vs**2)
 B=(ss-pp-(sg-pg)/R)/ks**2/(m.density*vs**2)
 for dr,expected in [('transverse',{'ut': A}),('vertical',{'uz': A+B*(dz/R)**2,'ux': B*r*dz/R**2}),('radial',{'ux': A+B*(r/R)**2,'uz': B*r*dz/R**2})]:
  vals=sr.synthetic_sensor_records(prof,[f],r,source_depth_m=350.,receiver_depth_m=350.+dz,source_direction=dr,components=tuple(expected),rtol=1e-6)
  for key,v in expected.items():
   np.testing.assert_allclose(vals[key][0],v,rtol=1e-6,atol=1e-20)


@pytest.mark.parametrize('model',[a,b])
def test_reciprocity(model):
    def get(s,z,d,c):
        return solve(model,[4.,20.,49.],[2.,20.,55.],source_depth_m=s,
            receiver_depth_m=z,source_direction=d,components=c,rtol=1e-6)[c]
    for d,c,dr,cr,sign in [('vertical','uz','vertical','uz',1),('radial','ux','radial','ux',1),
                           ('transverse','ut','transverse','ut',1),('vertical','ux','radial','uz',-1)]:
        for zs,zr in [(1.,7.),(5.,5.),(0.,9.)]:
            np.testing.assert_allclose(get(zs,zr,d,c), sign*get(zr,zs,dr,cr),rtol=2e-6,atol=1e-20)


def test_pressure_normalization_and_water_dipoles():
    # Check reciprocity across the interface and differentiate the volume source.
    f=np.array([8.,20.,45.])
    factor=1j*2*np.pi*f[:,None]*b.water.density
    def get(zs,zr,d,c,r=5.):
        return solve(b,f,[r],source_depth_m=zs,receiver_depth_m=zr,source_direction=d,components=c,rtol=1e-7)[c]
    def Q(s,z,r=5.):
        return get(s,z,'monopole','p',r)
    eps=.0002
    np.testing.assert_allclose(Q(-8.,-2.),Q(-2.,-8.),rtol=1e-7)
    np.testing.assert_allclose(get(-8.,-2.,'vertical','p'),(Q(-8.-eps,-2.)-Q(-8.+eps,-2.))/(2*eps*factor),rtol=2e-6)
    np.testing.assert_allclose(get(-8.,-2.,'radial','p'),(Q(-8.,-2.,5+eps)-Q(-8.,-2.,5-eps))/(2*eps*factor),rtol=2e-6)
    np.testing.assert_allclose(get(3.,-4.,'vertical','p'),2j*np.pi*f[:,None]*get(-4.,3.,'monopole','uz'),rtol=1e-6)
    assert np.max(abs(Q(-4.,-15.+1.e-8))/abs(Q(-4.,-12.)))<1e-7


@pytest.mark.parametrize('direction,components',[('vertical',('uz','ux','exx','p')),('radial',('uz','ux','exx','p')),('transverse',('ut',))])
def test_surface_limit(direction,components):
    kw={'components': components,'source_direction': direction,'rtol': 2.e-5}
    surface=solve(b,[20.],[1.,8.,18.],**kw)
    adjacent=solve(b,[20.],[1.,8.,18.],source_depth_m=1.e-7,**kw)
    for c in components:
        np.testing.assert_allclose(surface[c],adjacent[c],rtol=1.e-4,atol=1.e-18)


def test_geometry_controls_and_order():
    u=solve(a,[18,10,18],[0,3,3,0],receiver_depth_m=[2,5,1,2],source_depth_m=1,components=['uz','ux'])
    assert (u['ux'][:,0]==0).all()
    assert np.array_equal(u['uz'][0],u['uz'][2])
    assert np.array_equal(u['uz'][:,0],u['uz'][:,3])
    assert not np.array_equal(u['uz'][:,1],u['uz'][:,2])
    radial=solve(a,18,[-3.,3.],receiver_depth_m=2.,source_depth_m=5.,source_direction='radial',components=['ux','uz','exx'])
    for v in radial.values():
        np.testing.assert_allclose(v[:,0],-v[:,1])
    for x,s,z,c in [(0,1,1,'uz'),(3,-16,0,'uz'),(3,0,4,'p'),(3,0,-1,'uz'),(3,3,[4,5],'ux'),(3,True,5,'uz')]:
        with pytest.raises(ValueError):
            solve(b,18,x,source_depth_m=s,receiver_depth_m=z,components=c)
    with pytest.raises(sr.SyntheticConvergenceError):
        solve(b,18,2.,source_depth_m=1,max_samples=32)


def test_workflow(tmp_path):
    src=sr.prepare_source(frequency=20.,max_frequency=65.,sample_interval=.002,record_duration=.4,center_time=.15,peak_force=1000.)
    groups=[{'type': 'vertical_displacement','x_m': [0.]*3,'depth_m': [6,1,2]},
            {'type': 'pressure','x_m': [4.,7.],'depth_m': -2.}]
    cache=sim.ResponseCache()
    def run(zs):
        return sim.run_simulation(b,groups,src,cache=cache,source_depth_m=zs)
    data=run(3.)
    assert run(3.)['solved_frequencies']==0
    assert run(4.)['reused_frequencies']==0
    assert sim.plot_dispersion(data['groups'][0],data['frequency_hz']) is None
    sim.export_simulation(data,tmp_path,waveform_formats=['csv','su'])
    with np.load(tmp_path/'simulation_records.npz') as record:
        assert list(record['group_0_depth_m'])==[1,2,6]
    assert json.loads((tmp_path/'simulation_settings.json').read_text())['source_depth_m']==3.
    assert '_z=1.0m' in next(tmp_path.rglob('*vertical*.csv')).read_text().splitlines()[0]



def test_suspended_inline_dipole():
    # A unit horizontal force is the horizontal derivative of the acoustic
    # volume response divided by i*omega*rho. On the axis use the +x limit.
    f=np.array([8.,20.,45.])
    scale=1j*2*np.pi*f[:,None]*b.water.density
    def response(x,kind):
        return solve(b,f,x,source_depth_m=-3.,receiver_depth_m=4.,source_direction=kind,
                     components=['ux','uz','exx'],rtol=1e-7)
    eps=.0005
    r=np.array([2.,7.])
    plus=response(r+eps,'monopole')
    minus=response(r-eps,'monopole')
    inline=response(r,'radial')
    for key in inline:
        np.testing.assert_allclose(inline[key],(plus[key]-minus[key])/(2*eps*scale),rtol=2.e-5)
    axis=response([0.],'radial')
    np.testing.assert_allclose(axis['ux'],response([eps],'monopole')['ux']/(eps*scale),rtol=2.e-5)
    assert not axis['uz'].any()


@pytest.mark.parametrize("path,sign", [(1, 1), (2, -1)])
def test_hankel_tails(path, sign):
    from scipy.special import hankel1, hankel2
    ordinary = hankel1 if path == 1 else hankel2
    x = np.array([.2+.1j, 5+6j, 80+120j, 940+800j, 1e6+8e5j])
    if sign < 0:
        x = x.conj()
    with np.errstate(under="raise", invalid="raise"):
        pair = depth._cylindrical(x, path)
    for order, actual in enumerate(pair):
        np.testing.assert_allclose(actual[:3], ordinary(order, x[:3]), rtol=2e-13, atol=0)
        np.testing.assert_array_equal(actual[3:], [0., 0.])


@pytest.mark.parametrize("direction,component,z", [
    ("vertical","uz",5.), ("radial","ux",5.), ("transverse","ut",5.),
    ("monopole","p",-5.)])
def test_common_depth_wide_aperture(direction, component, z):
    # A short offset sets the integration range for the entire array.
    # Only the long offsets encounter extreme imaginary arguments.
    def record(r):
        return solve(b, 20., r, source_depth_m=z, receiver_depth_m=z,
                     source_direction=direction, components=component,
                     rtol=1e-6)[component][0]
    offsets = [1., 5., 30., 80.]
    single = [record([r])[0] for r in offsets]
    np.testing.assert_allclose(record(offsets), single, rtol=3.e-6, atol=0.)
