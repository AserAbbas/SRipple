"""Regression cases supplied by the independent 0.1.15 review.

References use an analytic single-layer equation with small loss increments,
face-referenced SH interfaces, Cauchy residues and independent code comparisons.
"""
import numpy as np
import pytest
from scipy.optimize import root

import sripple as pm
from sripple import love


def mud():
    return pm.SeabedProfile.from_arrays([10],[60,250],[1480,1700],[1500,1900],water_depth=70,dp=[.01,.01],ds=[.03,.02])


def edt(loss=False):
    kw={'dp': [.025,.04,.01],'ds': [.025,.04,.01]} if loss else {}
    return pm.SeabedProfile.from_arrays([5,3],[250,150,350],[500,300,700],[1800]*3,**kw)


def analytic_path(profile,f,seed,steps=400,signed_q=False):
    """Independent single-layer sine/cosine characteristic, without library kernels."""
    layer=profile.layers[0];hs=profile.halfspace;w=2*np.pi*f
    # In the guided layer, vertical alpha values remain separated even when
    # horizontal k values nearly coincide. This independent coordinate avoids
    # reproducing the very branch-jump error being tested.
    value=np.sqrt(seed*seed-(w/hs.vs)**2+0j) if signed_q else np.sqrt((w/layer.vs)**2-seed*seed+0j)
    for fraction in np.linspace(0,1,steps+1)[1:]:
        mu=layer.density*layer.vs**2*(1-2j*layer.ds*fraction)
        muh=hs.density*hs.vs**2*(1-2j*hs.ds*fraction);base=value
        def equation(x, base=base, mu=mu, muh=muh):
            trial=base*(1+complex(*x)) if not signed_q else base+max(abs(seed),1.)*complex(*x)
            if signed_q:
                q=trial;k=np.sqrt(q*q+hs.density*w*w/muh+0j)
                alpha=np.sqrt(layer.density*w*w/mu-k*k+0j)
            else:
                alpha=trial;k=np.sqrt(layer.density*w*w/mu-alpha*alpha+0j)
                q=np.sqrt(k*k-hs.density*w*w/muh+0j)
            a=mu*alpha*np.sin(alpha*layer.thickness);b=muh*q*np.cos(alpha*layer.thickness)
            residual=(a-b)/max(abs(a)+abs(b),np.finfo(float).tiny)
            return [residual.real,residual.imag]
        solved=root(equation,[0.,0.],tol=1e-12)
        assert np.linalg.norm(equation(solved.x))<1e-8
        value=base*(1+complex(*solved.x)) if not signed_q else base+max(abs(seed),1.)*complex(*solved.x)
    if signed_q:return np.sqrt(value*value+hs.density*w*w/muh+0j),value
    return np.sqrt(layer.density*w*w/mu-value*value+0j)


@pytest.mark.parametrize('frequency',[74.,78.,82.,86.,90.,94.,98.])
def test_nearly_coincident_modes_keep_analytic_loss_path_labels(frequency):
    p=mud();r=pm.compute_love_modes(p,[frequency])
    for j in range(3):
        expected=analytic_path(p,frequency,r.elastic_wavenumber[0,j])
        assert r.accepted[0,j]
        assert r.complex_wavenumber[0,j]==pytest.approx(expected,rel=2e-10)
    assert len(np.unique(r.complex_wavenumber[0,r.accepted[0]]))==r.accepted.sum()
    if frequency==74.:
        assert r.velocity[0,0]==pytest.approx(60.09325114160544,rel=1e-10)
        assert r.velocity[0,1]==pytest.approx(60.19235940428861,rel=1e-10)


def independent_interface_residual(p,k,w):
    hs=p.halfspace;scale=hs.density*hs.vs*w
    n=len(p.layers);A=np.zeros((2*n+1,2*n+1),complex);ends=[]
    for layer in p.layers:
        mu=layer.density*layer.vs**2*(1-2j*(layer.ds or 0.));q=np.sqrt(k*k-layer.density*w*w/mu+0j);e=np.exp(-q*layer.thickness)
        ends.append((np.array([[1,e],[-mu*q/scale,mu*q*e/scale]]),np.array([[e,1],[-mu*q*e/scale,mu*q/scale]])))
    muh=hs.density*hs.vs**2*(1-2j*(hs.ds or 0.));qh=np.sqrt(k*k-hs.density*w*w/muh+0j)
    A[0,:2]=ends[0][0][1]
    for j in range(n):
        rows=slice(1+2*j,3+2*j);A[rows,2*j:2*j+2]=ends[j][1]
        if j+1<n:A[rows,2*j+2:2*j+4]=-ends[j+1][0]
        else:A[rows,-1]=[-1,muh*qh/scale]
    for _ in range(3):
        A/=np.maximum(abs(A).max(1),1e-300)[:,None];A/=np.maximum(abs(A).max(0),1e-300)[None,:]
    s=np.linalg.svd(A,compute_uv=False);return s[-1]/s[0]


@pytest.mark.parametrize('damped',[False,True])
def test_buried_guides_are_accepted_and_match_independent_interfaces(damped):
    p=edt(damped);r=pm.compute_love_modes(p,[46.,60.,80.,100.])
    assert r.accepted.sum()==np.isfinite(r.elastic_wavenumber).sum()==20
    for i,f in enumerate(r.frequency):
        for j in np.flatnonzero(r.accepted[i]):
            assert independent_interface_residual(p,r.complex_wavenumber[i,j],2*np.pi*f)<1e-8
    shape=pm.love_mode_shape(r,frequency_index=2,mode_index=0,max_depth=20.,points=1001)
    assert abs(shape.ut[0])<1e-3
    assert 5.<shape.depth[np.argmax(abs(shape.ut))]<8.
    mu=250**2*1800*(1-2j*(.025 if damped else 0.));w=2*np.pi*80
    q=np.sqrt(shape.wavenumber**2-1800*w*w/mu+0j)
    j=np.argmin(abs(shape.depth-5.))
    assert shape.ut[j]/shape.ut[0]==pytest.approx(np.cosh(q*5.),rel=2e-7)


@pytest.mark.parametrize('frequency',[34.,90.])
def test_cutoff_continuation_is_classified_using_signed_halfspace_q(frequency):
    p=mud();r=pm.compute_love_modes(p,[frequency]);j=np.flatnonzero(np.isfinite(r.elastic_wavenumber[0]))[-1]
    expected,q=analytic_path(p,frequency,r.elastic_wavenumber[0,j],steps=800,signed_q=True)
    assert r.tracked_wavenumber[0,j]==pytest.approx(expected,rel=2e-9)
    assert q.real<0 and r.branch_status[0,j]=='nondecaying'
    assert not r.accepted[0,j] and np.isnan(r.velocity[0,j])
    assert r.diagnostics['accuracy']['converged'] and 'Re(q_H)' in r.messages[0,j]


def test_high_loss_reversal_modes_converge_without_loosening_residual_tolerance():
    p=pm.SeabedProfile.from_arrays([6,8],[250,130,350],[1600,1520,1750],[1900,1700,1950],water_depth=10,dp=[.02,.02,.01],ds=[.10,.30,.02])
    r=pm.compute_love_modes(p,[10.,40.,80.])
    assert r.accepted.sum()==20 and r.options.residual_tolerance==1e-8
    assert np.nanmax(r.residual)<1e-8
    for i,f in enumerate(r.frequency):
        for j in np.flatnonzero(r.accepted[i]):assert independent_interface_residual(p,r.complex_wavenumber[i,j],2*np.pi*f)<1e-8


def test_automatic_mode_count_supports_147_modes_and_explicit_limit_still_works():
    p=pm.SeabedProfile.from_arrays([30],[80,400],[800,1600],[1700,2000])
    r=pm.compute_love_modes(p,[200.]);assert r.accepted.sum()==147 and r.options.max_modes is None
    with pytest.raises(pm.LoveError,match='147'):pm.compute_love_modes(p,[200.],options=pm.LoveOptions(max_modes=64))


@pytest.mark.parametrize('component',['ut','uz','ux','exx'])
def test_low_frequency_short_offsets_pass_checked_grid_and_tighter_repeat(component):
    p=pm.SeabedProfile.from_arrays([10],[200,400],[400,800],[1800,2000],dp=[.02,.02],ds=[.02,.02])
    direction='transverse' if component=='ut' else 'vertical';r=[.5,1.,2.]
    a,info=pm.synthetic_sensor_records(p,[.2],r,components=component,source_direction=direction,return_info=True)
    b=pm.synthetic_sensor_records(p,[.2],r,components=component,source_direction=direction,rtol=1e-5)
    assert info[0]['range_converged'] and info[0]['step_converged'] and info[0]['n_k']<200000
    np.testing.assert_allclose(a[component],b[component],rtol=2e-4)


def test_tight_long_offset_transverse_integral_and_explicit_damping_defaults():
    p=pm.SeabedProfile.from_arrays([10],[200,400],[400,800],[1800,2000])
    r=[2.,5.,10.,20.,40.,80.,150.]
    a,info=pm.synthetic_sensor_records(p,[50.],r,damping=.02,components='ut',source_direction='transverse',rtol=1e-5,return_info=True)
    b=pm.synthetic_sensor_records(p,[50.],r,components='ut',source_direction='transverse',rtol=5e-6,damping=.02)
    assert info[0]['n_k']<2000000 and info[0]['step_converged']
    np.testing.assert_allclose(a['ut'],b['ut'],rtol=5e-5)
    elastic, checks = pm.synthetic_sensor_records(
        p, [50.], r, components="ut", source_direction="transverse",
        damping=0., return_info=True,
    )
    assert checks[0]["step_converged"] and checks[0]["range_converged"]
    assert np.isfinite(elastic["ut"]).all()

def test_resolved_exclusions_are_exported_and_unresolved_paths_remain_blocked(tmp_path,monkeypatch):
    import json

    from sripple.notebook import helpers as ui
    monkeypatch.setattr(ui,'notice',lambda *args,**kwargs:None)
    r=pm.compute_love_modes(mud(),[34.])
    ui.export_love(r,tmp_path)
    with np.load(tmp_path/'love_modes.npz',allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['branch_status'],r.branch_status.astype(str))
        np.testing.assert_array_equal(saved['tracked_wavenumber'],r.tracked_wavenumber)
        assert 'nondecaying' in saved['branch_status']
    payload=json.loads((tmp_path/'love_modes.json').read_text())
    assert payload['diagnostics']['accuracy']['converged']
    assert 'nondecaying' in (tmp_path/'love_modes.csv').read_text()
    def fail(*args,**kwargs):raise pm.LoveError('forced unresolved association')
    monkeypatch.setattr(love,'_continue_roots',fail)
    unresolved=pm.compute_love_modes(mud(),[34.],strict=False)
    assert np.all(unresolved.branch_status[np.isfinite(unresolved.elastic_wavenumber)]=='unresolved')
    with pytest.raises(ValueError):ui.export_love(unresolved,tmp_path/'unresolved')


@pytest.mark.parametrize('layered',[False,True])
def test_exact_homogeneous_sh_subtraction_preserves_the_fourier_response(layered):
    from sripple.love import _reflected_sh_green
    p=pm.SeabedProfile.from_arrays([10] if layered else [],[200,400] if layered else [200],
        [400,800] if layered else [400],[1800,2000] if layered else [1800],
        dp=[.02,.02] if layered else [.02],ds=[.02,.02] if layered else [.02])
    w=2*np.pi*10;k=np.r_[0.,np.geomspace(.001,100,160)]
    top=p.layers[0] if p.layers else p.halfspace
    mu=top.density*top.vs**2*(1-2j*top.ds);q=np.sqrt(k*k-top.density*w*w/mu+0j)
    reference=1/(mu*q)
    rebuilt=reference+_reflected_sh_green(p,k,w,0.)
    np.testing.assert_allclose(rebuilt,pm.sh_surface_green(p,k,w),rtol=3e-12,atol=1e-23)