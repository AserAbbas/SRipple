"""Inline source tests. Independent Lamb spectra and contour residues."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import jv
import pytest
import sripple as sr
from _state_space_reference import boundary, continuum_root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'examples'))
import simulation_helpers as sim


def model(wet,layered=False,law='hysteretic'):
    return sr.SeabedProfile((sr.Layer(6,150,370,1700,.02,.03),) if layered else (),
        sr.HalfSpace(250,500,1800,.02,.02),sr.Water(10) if wet else None,law,20.)


def lamb_reference(wet,r,cut=1500):
    # Independent scalar Lamb solution. Solid half-space only under a finite
    # water layer. Direct composite Gauss integration with J0,J1,J2,J3.
    # Subtract only static terms, average end points half a cycle apart.
    w=2*np.pi*10
    mu=1800*250**2*(1-.04j)
    b=1800*w*w/mu
    a=b/4
    A=1/(2*mu*(1-a/b))
    C=A*a/b
    L=1000*w*w if wet else 0.
    upper=cut/r
    n=int(np.ceil((upper-1)*r/np.pi))
    edges=np.r_[np.linspace(0,1,401),np.linspace(1,upper,n+1)[1:],upper+np.pi/r]
    nodes,weights=np.polynomial.legendre.leggauss(12)
    k=(edges[:-1,None]+np.diff(edges)[:,None]*(nodes+1)/2).ravel()
    wt=(np.diff(edges)[:,None]*weights/2).ravel()
    wt[-len(nodes):]*=.5
    u=k.astype(np.longdouble)
    p=np.sqrt(u*u-a)
    s=np.sqrt(u*u-b)
    den=mu*((2*u*u-b)**2-4*u*u*p*s)
    xx=-b*s/den
    zz=-b*p/den
    zx=-1j*u*(2*p*s-2*u*u+b)/den
    q=np.sqrt(u*u-(w/1500)**2+0j)
    load=L*np.tanh(np.where(q.real>3.,30.,10*q))/q
    xx=xx-load*zx*zx/(1-load*zz)
    zx=zx/(1-load*zz)
    x=k*r
    j0,j1,j2,j3=(jv(m,x) for m in range(4))
    long=(j0-j2)/2
    transverse=(j0+j2)/2
    dl=(j3-3*j1)/4
    dt=-(j1+j3)/4
    X=k*xx-A
    Y=k/(mu*s)-1/mu
    Z=1j*k*zx
    rates={'ux':(X*long+Y*transverse,1/(mu*r)),
           'uz':((Z-C)*j1,C/r),
           'exx':(k*(X*dl+Y*dt),-1/(mu*r*r))}
    if wet:rates['p']=((load*Z-L*C/k)*j1,L*C)
    return {key:complex((np.sum(wt*y)+const)/(2*np.pi)) for key,(y,const) in rates.items()}


@pytest.mark.parametrize('wet',[False,True])
def test_inline_lamb_spectra(wet):
    distances=[2.,17.,40.]
    ref=[lamb_reference(wet,r) for r in distances]
    actual=sr.synthetic_sensor_records(model(wet),[10.],distances,components=tuple(ref[0]),
        source_direction='radial',rtol=1e-6)
    for c in actual:
        np.testing.assert_allclose(actual[c][0],[row[c] for row in ref],rtol=5e-5)


@pytest.mark.parametrize('wet',[False,True])
@pytest.mark.parametrize('law',['hysteretic','kjartansson','kelvin_voigt'])
def test_inline_residue_and_reciprocity(wet,law,tmp_path):
    p=model(wet,True,law)
    fr=[6.,18.,28.]
    a=sr.compute_modes_auto(p,fr,source_direction='radial')
    b=sr.compute_modes_auto(p,fr)
    assert a.source_direction=='radial' and b.source_direction=='vertical'
    np.testing.assert_allclose(a.velocity,b.velocity,rtol=2e-4)
    np.testing.assert_allclose(a.attenuation,b.attenuation,rtol=2e-3)
    np.testing.assert_allclose(a.amplitude['uz'],b.amplitude['ux'],rtol=.005)
    assert a.save(tmp_path/'radial.spm') is not False
    restored=sr.load_result(tmp_path/'radial.spm')
    assert restored.source_direction=='radial'
    np.testing.assert_array_equal(restored.predominant('ux')[1],a.predominant('ux')[1])
    for i,j in zip(*np.where(np.isfinite(a.velocity))):
        w=2*np.pi*fr[i]
        resolved=p.at_frequency(fr[i])
        pole=continuum_root(resolved,a.complex_wavenumber[i,j],w)
        dk=abs(pole)*1e-4*np.exp(2j*np.pi*np.arange(24)/24)
        vals=[]
        for z in pole+dk:
            Z,scale=boundary(resolved,z,w)
            vals.append(np.linalg.solve(Z,[-1.,0.])/scale)
        ux,uz=np.abs(pole*np.mean(np.array(vals)*dk[:,None],axis=0))
        expected=dict(ux=ux,uz=uz,exx=abs(pole)*ux)
        if wet:
            q=np.sqrt(pole*pole-(w/1500)**2)
            expected['p']=abs(1000*w*w*np.tanh(q*10)/q)*uz
        for c,value in expected.items():
            assert a.amplitude[c][i,j]==pytest.approx(value,rel=.005,abs=1e-22)


@pytest.mark.parametrize('wet',[False,True])
@pytest.mark.parametrize('law',['hysteretic','kjartansson','kelvin_voigt'])
def test_inline_layered_wavefield(wet,law):
    p=model(wet,True,law)
    r=np.array([3.,15.])
    h=.001
    comp=['ux','exx','uz']+(['p'] if wet else [])
    a=sr.synthetic_sensor_records(p,[12.],np.r_[r,-r,r-h,r+h],components=comp,
        source_direction='radial',rtol=1e-6)
    b=sr.synthetic_sensor_records(p,[12.],r,components='ux',rtol=1e-6)
    for c in comp:np.testing.assert_allclose(a[c][0,:2],-a[c][0,2:4],rtol=1e-12)
    np.testing.assert_allclose(a['uz'][0,:2],-b['ux'][0],rtol=2e-5)
    np.testing.assert_allclose(a['exx'][0,:2],(a['ux'][0,6:]-a['ux'][0,4:6])/(2*h),rtol=3e-5)


def test_signed_groups_cache_and_exports(tmp_path):
    p=model(True,True)
    s=sr.prepare_source('sinusoid',frequency=8.)
    cache=sim.ResponseCache()
    groups=[dict(type=t,x_m=[-8.,12.]) for t in ['vertical_velocity','radial_displacement','pressure']]
    groups.append(dict(type='inline_strain',x_m=[-8.,12.],gauge_length_m=2.))
    def run(direction):
        return sim.run_simulation(p,groups,s,source_x_m=2.,source_direction=direction,cache=cache)
    v=run('vertical')
    a=run('radial')
    assert a['solved_frequencies']>0 and run('radial')['solved_frequencies']==0
    for g in a['groups']:np.testing.assert_array_equal(g['traces'][:,0],-g['traces'][:,1])
    sim.tighter_check(a)
    assert sim.export_simulation(a,tmp_path)['source_direction']=='radial'
    x=sr.synthetic_sensor_records(p,[8.],[9.,11.],source_direction='radial',components='ux',rtol=1e-6)['ux'][0]
    assert a['groups'][3]['transfer'][0,1]==pytest.approx((x[1]-x[0])/2,rel=.001,abs=1e-22)
    np.testing.assert_array_equal(v['groups'][0]['transfer'][:,0],v['groups'][0]['transfer'][:,1])


def test_source_errors():
    p=model(False)
    with pytest.raises(ValueError,match='radial'):sr.compute_modes_auto(p,[10],source_direction='transverse')
    with pytest.raises(ValueError,match='nonzero'):sr.synthetic_sensor_records(p,[10],[0],source_direction='radial')
    with pytest.raises(ValueError,match='supports'):sr.synthetic_sensor_records(p,[10],[2],components='ut',source_direction='radial')
    with pytest.raises(ValueError,match='water'):sr.synthetic_sensor_records(p,[10],[2],components='p',source_direction='radial')


