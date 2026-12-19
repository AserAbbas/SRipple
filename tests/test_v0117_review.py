"""Regression checks for the 0.1.16 review and notebook usability changes."""
from pathlib import Path
import inspect
import sys
import warnings
import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sripple as pm
from sripple import love
from sripple import _love_matching as matching
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples'))
import notebook_helpers as ui
import simulation_helpers as sim

def model():
    return pm.SeabedProfile.from_arrays([10.],[150.,400.],[500.,800.],[1800.,2000.],dp=[.02,.02],ds=[.03,.02])

def test_custom_output_folder_overrides_environment_and_preserves_runs(tmp_path,monkeypatch):
    fallback=tmp_path/'environment';chosen=tmp_path/'chosen results with spaces'
    monkeypatch.setenv('SRIPPLE_NOTEBOOK_OUTPUT_PARENT',str(fallback))
    one=ui.new_run_folder('synthetic_simulation',output_parent=chosen)
    (one/'keep.txt').write_text('preserved')
    two=ui.new_run_folder('synthetic_simulation',output_parent=str(chosen))
    assert one.parent==two.parent==chosen.resolve() and one!=two
    assert (one/'keep.txt').read_text()=='preserved' and not fallback.exists()
    assert ui.new_run_folder('synthetic').parent==fallback.resolve()

def test_output_folder_relative_path_and_home_expansion(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert ui.resolve_output_folder('relative results')==tmp_path/'relative results'
    monkeypatch.setenv('USERPROFILE',str(tmp_path))
    assert ui.resolve_output_folder('~/scholte-output-test')==Path('~/scholte-output-test').expanduser().resolve()

@pytest.mark.parametrize('name',['','..','.','../escape','a/b',r'a\b','C:escape'])
def test_run_name_rejects_path_components(tmp_path,name):
    with pytest.raises(ValueError):ui.new_run_folder(name,output_parent=tmp_path)

@pytest.mark.parametrize('value',['','   '])
def test_blank_output_folder_is_not_silently_current_directory(value):
    with pytest.raises(ValueError):ui.resolve_output_folder(value)

def test_output_folder_cannot_be_an_existing_file(tmp_path):
    p=tmp_path/'file';p.write_text('keep')
    with pytest.raises(OSError):ui.resolve_output_folder(p)
    assert p.read_text()=='keep'

def test_das_empty_complex_mode_slots_do_not_warn_or_change_finite_values():
    f=np.array([10.,20.]);v=np.array([[150.,np.nan],[160.,250.]])
    a=np.array([[1.,np.nan],[2.,.5]])
    result=pm.ModalResult(f,v,{'exx':a},model(),attenuation=np.array([[.01,np.nan],[.02,.03]]))
    with warnings.catch_warnings():
        warnings.simplefilter('error',RuntimeWarning)
        value=result.sensor_amplitude('exx',5.)
    k=result.complex_wavenumber;finite=np.isfinite(k)
    np.testing.assert_array_equal(value[finite],a[finite]*abs(np.sinc(k[finite]*5/(2*np.pi))))
    assert np.isnan(value[0,1])

def test_dispersion_masks_short_aperture_picks_but_retains_power_and_raw_values(monkeypatch):
    monkeypatch.setattr(ui,'notice',lambda *args,**kwargs:None)
    f=np.array([.5,2.,10.,20.]);r=np.arange(20.,80.01,2.)
    group=dict(offset_m=r,spectra=np.exp(2j*np.pi*f[:,None]*r/200),label='test',component='uz',gauge_length_m=None)
    fig,data=sim.plot_dispersion(group,f,velocity_min=80,velocity_max=600,velocity_step=2)
    np.testing.assert_allclose(data['raw_picks_m_s'],200.)
    assert data['pick_usable'].tolist()==[False,False,True,True]
    assert np.isnan(data['picks_m_s'][:2]).all()
    fig2,unscreened=sim.plot_dispersion(group,f,min_aperture_wavelengths=0)
    np.testing.assert_array_equal(data['power'],unscreened['power'])
    assert np.isfinite(unscreened['picks_m_s']).all()
    plt.close(fig);plt.close(fig2)

def test_dispersion_boundary_maximum_is_hidden_with_aperture_screen_disabled(monkeypatch):
    monkeypatch.setattr(ui,'notice',lambda *args,**kwargs:None)
    f=np.array([10.]);r=np.arange(20.,80.01,2.)
    group=dict(offset_m=r,spectra=np.exp(2j*np.pi*f[:,None]*r/700),label='boundary',component='uz',gauge_length_m=None)
    fig,data=sim.plot_dispersion(group,f,min_aperture_wavelengths=0)
    assert data['raw_picks_m_s'][0]==600 and np.isnan(data['picks_m_s'][0])
    plt.close(fig)

@pytest.mark.parametrize('q',[0j,1e-8+.00000001j,.2+.3j,10.+2j])
def test_optimized_end_fields_match_general_bounded_basis(q):
    np.testing.assert_allclose(matching._end_basis(q,3.,3e7,4e6),
        matching.basis(q,3.,[0.,3.],3e7,4e6),rtol=3e-15,atol=1e-15)

def test_single_final_path_disagreement_preserves_other_verified_modes(monkeypatch):
    original=love._continue_roots;baseline=pm.compute_love_modes(model(),[40.])
    assert baseline.accepted.sum()>=3
    def altered(*args,**kwargs):
        q,info=original(*args,**kwargs)
        factor=args[5] if len(args)>5 else kwargs.get('step_factor',1.)
        if factor==.5:q=q.copy();q[1]+=.001*abs(q[1])
        return q,info
    monkeypatch.setattr(love,'_continue_roots',altered)
    result=pm.compute_love_modes(model(),[40.],strict=False)
    assert result.branch_status[0,1]=='unresolved'
    assert not result.accepted[0,1] and np.isnan(result.amplitude['ut'][0,1])
    other=np.arange(result.accepted.shape[1])!=1
    assert result.accepted[0,other].all()
    np.testing.assert_array_equal(result.complex_wavenumber[0,other],baseline.complex_wavenumber[0,other])
    assert not result.diagnostics['accuracy']['converged']
    with pytest.raises(pm.LoveError) as raised:pm.compute_love_modes(model(),[40.])
    assert raised.value.result.accepted[0,other].all()

def test_duplicate_final_pair_invalidates_both_members(monkeypatch):
    original=love._continue_roots
    def duplicate(*args,**kwargs):
        q,info=original(*args,**kwargs)
        factor=args[5] if len(args)>5 else kwargs.get('step_factor',1.)
        if factor==.5:q=q.copy();q[1]=q[0]
        return q,info
    monkeypatch.setattr(love,'_continue_roots',duplicate)
    result=pm.compute_love_modes(model(),[40.],strict=False)
    assert not result.accepted[0,:2].any() and result.accepted[0,2:].all()

def test_newton_failure_uses_checked_root_fallback(monkeypatch):
    p=model();w=2*np.pi*20;options=pm.LoveOptions()
    seed=love._elastic_roots(p,w,options)[0][0];q=np.sqrt(seed**2-(w/p.halfspace.vs)**2+0j)
    original_value=matching.Frame.value;original_root=matching.root;calls=[];values=[]
    def flat_initial(self,boundary):
        value=original_value(self,boundary);values.append(value)
        return values[0] if len(values)<=3 else value
    def record_root(*args,**kwargs):
        calls.append(True);return original_root(*args,**kwargs)
    monkeypatch.setattr(matching.Frame,'value',flat_initial);monkeypatch.setattr(matching,'root',record_root)
    _,boundary,_,residual=matching.polish(p,w,0.,.25,q,options)
    assert calls and residual<=options.residual_tolerance and boundary.k.imag>0

@pytest.mark.parametrize('module',['notebook_helpers','simulation_helpers'])
def test_public_notebook_function_parameters_have_help(module):
    value=ui if module=='notebook_helpers' else sim
    for name,obj in vars(value).items():
        if name.startswith('_') or not inspect.isfunction(obj) or obj.__module__!=module:continue
        doc=inspect.getdoc(obj) or ''
        assert 'Returns\n-------' in doc,name
        for parameter in inspect.signature(obj).parameters:assert parameter+' :' in doc,(name,parameter)

def test_notebooks_expose_output_folder_and_function_help():
    import json
    for name in ['synthetic_simulation']:
        nb=json.loads((ROOT/'examples'/f'{name}.ipynb').read_text(encoding='utf-8'))
        text='\n'.join(''.join(c['source']) for c in nb['cells'])
        assert 'OUTPUT_FOLDER = None' in text and 'output_parent=output_parent' in text
        assert 'Shift+Tab' in text and 'NOTEBOOK_FUNCTIONS.md' in text
    guide=(ROOT/'examples/NOTEBOOK_FUNCTIONS.md').read_bytes()
    guide.decode('utf-8');assert b'\r\r\n' not in guide

def test_geometry_water_label_is_inside_axes():
    p=pm.SeabedProfile(model().layers,model().halfspace,pm.Water(10.))
    fig=sim.plot_geometry(p,[dict(label='receivers',type='vertical_displacement',x_m=[20.,40.,60.])])
    ax=fig.axes[0];text=next(x for x in ax.texts if x.get_text()=='Water');lo,hi=ax.get_xlim()
    assert lo<text.get_position()[0]<hi and text.get_clip_on()
    plt.close(fig)


def test_root_correction_does_not_retain_every_dense_interface_matrix(monkeypatch):
    import weakref
    p=model();w=2*np.pi*20;options=pm.LoveOptions()
    seed=love._elastic_roots(p,w,options)[0][0];q=np.sqrt(seed**2-(w/p.halfspace.vs)**2+0j)
    original=matching.Boundary;live=weakref.WeakSet();peak=[0]
    class TrackedBoundary(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            live.add(self);peak[0]=max(peak[0],len(live))
    monkeypatch.setattr(matching,'Boundary',TrackedBoundary)
    _,_,_,residual=matching.polish(p,w,0.,.4,q,options)
    assert residual<=options.residual_tolerance
    assert peak[0]<=4
