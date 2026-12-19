"""Regression cases for 0.1.18: frequency-continuation recovery of Love slots.

The independent check below propagates the SH stress-displacement state with
matrix exponentials from the half-space and from the free surface to the top of
the buried layer; it does not use library kernels.
"""
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.linalg import expm
import sripple as pm


def high_loss():
    return pm.SeabedProfile.from_arrays([6,8],[250,130,350],[1600,1520,1750],[1900,1700,1950],
        water_depth=10,dp=[.005,.006,.003],ds=[.10,.30,.02])


def _mu(m):
    return m.density*m.vs**2*(1-2j*m.ds)


def independent_mismatch(p,k,w,iface=1):
    hs=p.halfspace;sc=hs.density*hs.vs**2*abs(k);mu=_mu(hs)
    q=np.sqrt(k*k-hs.density*w*w/mu+0j);q=q if q.real>=0 else -q
    bottom=np.array([1.,-mu*q/sc],complex)
    for layer in reversed(p.layers[iface:]):
        m=_mu(layer);A=np.array([[0,sc/m],[(m*k*k-layer.density*w*w)/sc,0]],complex)
        bottom=expm(-A*layer.thickness)@bottom;bottom/=np.linalg.norm(bottom)
    top=np.array([1.,0.],complex)
    for layer in p.layers[:iface]:
        m=_mu(layer);A=np.array([[0,sc/m],[(m*k*k-layer.density*w*w)/sc,0]],complex)
        top=expm(A*layer.thickness)@top;top/=np.linalg.norm(top)
    return abs(top[0]*bottom[1]-top[1]*bottom[0])


@pytest.mark.slow
def test_recovery_restores_all_roots_at_a_near_coalescence_and_flags_ambiguous_ranks():
    p=high_loss()
    without=pm.compute_love_modes(p,[72.],strict=False,options=pm.LoveOptions(frequency_rescue_steps=()))
    present=np.isfinite(without.elastic_wavenumber[0])
    assert present.sum()==11 and np.all(without.branch_status[0][present]=='unresolved')
    r=pm.compute_love_modes(p,[72.])   # strict: must not raise after recovery
    assert r.diagnostics['accuracy']['converged'] and r.accepted[0][present].all()
    status=r.branch_status[0][present].astype(str)
    assert list(np.flatnonzero(status=='unranked'))==[7,9] and (status=='accepted').sum()==9
    rescue=r.diagnostics['frequencies'][0]['frequency_rescue']
    assert rescue['applied'] and rescue['unranked_ranks']==[7,9] and len(rescue['recovered_ranks'])==11
    k=r.complex_wavenumber[0][present];w=2*np.pi*72.
    assert max(independent_mismatch(p,x,w) for x in k)<1e-11
    gap=abs(k[:,None]-k[None,:]);np.fill_diagonal(gap,np.inf)
    assert gap.min()/abs(k).max()>1e-2
    assert np.all(np.isfinite(r.amplitude['ut'][0][present])) and np.all(r.amplitude['ut'][0][present]>0)


@pytest.mark.slow
def test_recovery_refuses_a_rank_whose_two_directions_give_different_roots():
    p=high_loss()
    plain=pm.compute_love_modes(p,[95.],strict=False,options=pm.LoveOptions(frequency_rescue_steps=()))
    r=pm.compute_love_modes(p,[95.],strict=False)
    assert r.branch_status[0,14]=='unresolved' and not r.diagnostics['accuracy']['converged']
    rescue=r.diagnostics['frequencies'][0]['frequency_rescue']
    assert not rescue['applied'] and rescue['attempts'][-1]['result']=='the two directions give different root sets'
    np.testing.assert_array_equal(r.complex_wavenumber[0,:14],plain.complex_wavenumber[0,:14])
    with pytest.raises(pm.LoveError):pm.compute_love_modes(p,[95.])


def test_fully_resolved_frequencies_are_unchanged_by_recovery_option():
    p=pm.SeabedProfile.from_arrays([5,3],[250,150,350],[500,300,700],[1800]*3,dp=[.025,.04,.01],ds=[.025,.04,.01])
    a=pm.compute_love_modes(p,[10.,40.]);b=pm.compute_love_modes(p,[10.,40.],options=pm.LoveOptions(frequency_rescue_steps=()))
    np.testing.assert_array_equal(a.complex_wavenumber,b.complex_wavenumber)
    np.testing.assert_array_equal(a.amplitude['ut'],b.amplitude['ut'])
    assert all('frequency_rescue' not in check for check in a.diagnostics['frequencies'])


def test_recovery_option_validation():
    assert pm.LoveOptions(frequency_rescue_steps=[.001,.01]).frequency_rescue_steps==(.001,.01)
    assert pm.LoveOptions(frequency_rescue_steps=()).frequency_rescue_steps==()
    for bad in ([0.],[-.01],[.2],[np.nan],'0.01',.01):
        with pytest.raises(ValueError):pm.LoveOptions(frequency_rescue_steps=bad)


@pytest.mark.slow
def test_unranked_roots_plot_and_export(tmp_path,monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
    import notebook_helpers as ui
    monkeypatch.setattr(ui,'notice',lambda *args,**kwargs:None)
    r=pm.compute_love_modes(high_loss(),[71.,72.,73.])
    from sripple.plotting import plot_love_modes
    fig=plot_love_modes(r)
    labels=[line.get_label() for line in fig.axes[0].get_lines()]
    assert 'Rank ambiguous (unranked)' in labels
    plt.close(fig)
    ui.export_love(r,tmp_path)
    assert 'unranked' in (tmp_path/'love_modes.csv').read_text()
    with np.load(tmp_path/'love_modes.npz',allow_pickle=False) as saved:
        assert (saved['branch_status']=='unranked').sum()==2


def test_image_marker_caveat_is_documented():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
    import notebook_helpers as ui
    import simulation_helpers as sim
    for function in (ui.dispersion_image,sim.plot_dispersion):
        assert '2*pi/L' in function.__doc__ and 'use 2 or more' in function.__doc__
