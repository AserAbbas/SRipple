"""Run provenance, controls, persistence, confidence and performance guards."""
import json
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from sripple import (
    AccuracyError,
    AccuracyOptions,
    CalculationCancelled,
    CalculationTimeout,
    ElasticReferenceCache,
    HalfSpace,
    Layer,
    MeshOptions,
    ModalResult,
    RunControl,
    SeabedProfile,
    Water,
    compute_modes,
    compute_modes_auto,
    load_result,
    save_result,
)


def model():return SeabedProfile((),HalfSpace(200,400,1800))


def test_full_result_roundtrip_includes_fallback_damping(tmp_path):
    p=SeabedProfile((Layer(3,180,400,1700,dp=.02,ds=.03),),HalfSpace(250,500,1900),Water(4))
    r=compute_modes(p,[12,6,12],damping=.025)
    r.diagnostics['nonfinite']=np.nan
    path=tmp_path/'run.spm'
    r.save(path);restored=load_result(path)
    assert restored.profile==p
    assert restored.run_metadata['package_version']==__import__('sripple').__version__
    assert restored.run_metadata['settings']['damping']==.025
    assert restored.run_metadata['effective_materials'][1]['damping_law']=='hysteretic'
    assert restored.run_metadata['effective_materials'][0]['damping_law']=='hysteretic'
    for name in ['frequency','velocity','attenuation','tracking_ok','elastic_rank']:
        np.testing.assert_array_equal(getattr(restored,name),getattr(r,name))
    for s in r.amplitude:np.testing.assert_array_equal(restored.amplitude[s],r.amplitude[s])
    assert restored.diagnostics['mesh']==r.diagnostics['mesh']
    assert np.isnan(restored.diagnostics['nonfinite'])
    with pytest.raises(FileExistsError):save_result(r,path)
    save_result(r,path,overwrite=True)
    np.testing.assert_array_equal(load_result(path).velocity,r.velocity)
    with np.load(path,allow_pickle=False) as archive:
        manifest=json.loads(archive['manifest'].item())
        assert manifest['schema_version']==1
        assert all(not archive[k].dtype.hasobject for k in archive.files)


def test_confidence_flags_near_ties_and_unverified_frequencies():
    r=ModalResult(np.array([1.,2.,3.,4.]),np.array([[180,190]]*4),
        {'uz':np.array([[1.,.999],[1.,.8],[0.,0.],[1.,.5]])},model(),
        tracking_ok=np.ones((4,2),bool),diagnostics={'accuracy':{
            'frequency_converged': np.array([True,True,True,False]),
            'amplitudes_checked': True,'tolerances': {'amplitude_rtol':.005}}})
    c=r.predominant_confidence()
    assert c['near_tie'].tolist()==[True,False,False,False]
    assert c['reliable'].tolist()==[False,True,False,False]
    assert np.isnan(c['mode_index'][2])
    r.tracking_ok[1,1]=False
    assert not r.predominant_confidence()['reliable'][1]
    r.diagnostics=None
    with pytest.raises(ValueError):r.predominant_confidence()
    assert r.predominant_confidence(relative_tolerance=.005)['near_tie'][0]


def test_progress_and_threaded_cancellation():
    cancel=Event();events=[]
    def progress(event):
        events.append(event)
        if event['phase']=='eigenproblem_started':cancel.set()
    with pytest.raises(CalculationCancelled):
        compute_modes(model(),[2,4,8],n_jobs=2,control=RunControl(progress=progress,cancel=cancel))
    assert any(e['phase']=='eigenproblem_started' for e in events)
    complete=[]
    r=compute_modes(model(),[4,8],n_jobs=2,control=RunControl(progress=complete.append))
    assert complete[0]['phase']=='calculation_started'
    assert complete[-1]['phase']=='calculation_finished'
    assert r.run_metadata['control']['eigenproblems']==2


def test_time_limit_checks_after_native_eigensolve(monkeypatch):
    import sripple.control as c
    clock=[0.]
    monkeypatch.setattr(c.time,'monotonic',lambda:clock[0])
    def progress(e):
        if e['phase']=='eigenproblem_finished':clock[0]=2.
    with pytest.raises(CalculationTimeout):
        compute_modes(model(),[10],control=RunControl(progress=progress,max_seconds=1))


def test_frequency_bands_preserve_order_duplicates_and_accuracy():
    f=[20,2,6,2,12]
    r=compute_modes_auto(model(),f)
    np.testing.assert_array_equal(r.frequency,f)
    assert r.diagnostics['accuracy']['converged']
    assert len(r.diagnostics['accuracy']['bands'])==3
    np.testing.assert_array_equal(r.velocity[1],r.velocity[3])
    unbanded=compute_modes_auto(model(),f,accuracy=AccuracyOptions(frequency_band_ratio=None))
    np.testing.assert_allclose(r.velocity,unbanded.velocity,rtol=1e-4)
    assert r.run_metadata['operation']=='compute_modes_auto'


def test_global_solver_budget_and_partial_results():
    with pytest.raises(AccuracyError) as caught:
        compute_modes_auto(model(),[2,20],accuracy=AccuracyOptions(max_solver_calls=7))
    r=caught.value.result
    assert r is not None and r.diagnostics['accuracy']['solver_calls']==7
    assert r.diagnostics['accuracy']['frequency_converged'][0]
    assert not r.diagnostics['accuracy']['frequency_converged'][1]
    assert not r.diagnostics['accuracy']['converged']


def test_cancellation_retains_completed_bands(tmp_path):
    cancel=Event()
    def progress(e):
        if e['phase']=='band_finished':cancel.set()
    with pytest.raises(CalculationCancelled) as caught:
        compute_modes_auto(model(),[2,20],control=RunControl(progress=progress,cancel=cancel))
    r=caught.value.result
    assert r is not None
    assert np.isfinite(r.velocity[0]).any() and np.isnan(r.velocity[1]).all()
    assert not r.diagnostics['accuracy']['converged']
    assert r.run_metadata['settings']['status']=='interrupted'
    path=tmp_path/'partial.spm';r.save(path)
    assert not load_result(path).diagnostics['accuracy']['converged']


def test_reusable_cache_reduces_eigenproblems_without_changing_results():
    cache=ElasticReferenceCache();p=model()
    def run(damping,cache):
        control=RunControl()
        r=compute_modes_auto(p,[10],damping=damping,cache=cache,control=control)
        return r,control.eigenproblems
    _cold,_ncold=run(.02,cache)
    warm,nwarm=run(.03,cache)
    plain,nplain=run(.03,None)
    assert cache.stats()['hits']>0 and nwarm<nplain
    np.testing.assert_allclose(warm.complex_wavenumber,plain.complex_wavenumber,rtol=1e-12)
    for s in warm.amplitude:np.testing.assert_allclose(warm.amplitude[s],plain.amplitude[s],rtol=1e-12,equal_nan=True)


def test_cache_keys_and_size_limits():
    p=model();mesh=MeshOptions();cache=ElasticReferenceCache(max_entries=1)
    a=cache.get_or_build(p,[10],mesh)
    assert cache.get_or_build(SeabedProfile((),replace(p.halfspace,dp=.02,ds=.03)),[10],mesh) is a
    assert cache.get_or_build(p,[11],mesh) is not a
    assert cache.stats()['entries']==1
    tiny=ElasticReferenceCache(max_bytes=1)
    tiny.get_or_build(p,[10],mesh)
    assert tiny.stats()['entries']==0 and tiny.stats()['array_bytes']==0


@pytest.mark.parametrize('settings',[{'frequency_band_ratio':1},{'frequency_band_ratio':float('nan')}])
def test_band_validation(settings):
    with pytest.raises(ValueError):AccuracyOptions(**settings)


def test_budget_exhausted_before_next_band_explains_partial_return():
    options=AccuracyOptions(max_solver_calls=6)
    r=compute_modes_auto(model(),[2,20],accuracy=options,strict=False)
    assert r.diagnostics['accuracy']['solver_calls']==6
    assert 'budget' in r.diagnostics['accuracy']['reason']
    assert r.diagnostics['accuracy']['frequency_converged'].tolist()==[True,False]
    assert np.isnan(r.velocity[1]).all()


def test_cancel_at_completion_cannot_leave_success_status():
    cancel=Event()
    def progress(e):
        if e['phase']=='calculation_finished':cancel.set()
    with pytest.raises(CalculationCancelled) as caught:
        compute_modes_auto(model(),[10],control=RunControl(progress=progress,cancel=cancel))
    r=caught.value.result
    assert r is not None and not r.diagnostics['accuracy']['converged']
    assert r.run_metadata['settings']['status']=='interrupted'


def test_gauge_confidence_requires_its_own_tolerance():
    r=compute_modes_auto(model(),[10])
    with pytest.raises(ValueError,match='finite-gauge'):
        r.predominant_confidence('exx',gauge_length=5)
    assert r.predominant_confidence('exx',gauge_length=5,relative_tolerance=.01)['reliable'][0]


def test_merged_comparisons_follow_input_frequency_order(tmp_path):
    r=compute_modes_auto(model(),[20,2,6,2,12])
    checks=r.diagnostics['accuracy']['last_comparisons']
    assert checks['combined']['frequency_ok'].shape==(5,)
    assert checks['combined']['frequency_ok'].all()
    path=tmp_path/'banded.spm';r.save(path)
    restored=load_result(path)
    np.testing.assert_array_equal(restored.diagnostics['accuracy']['band_index'],r.diagnostics['accuracy']['band_index'])
    assert len(restored.diagnostics['accuracy']['bands'])==3
    assert restored.diagnostics['accuracy']['bands'][0]['solve_history']
    assert restored.run_metadata['settings']['strict'] is True
    assert restored.run_metadata['settings']['accuracy']['frequency_band_ratio']==2


def test_deadline_is_global_across_frequency_bands(monkeypatch):
    import sripple.control as c
    clock=[0.]
    monkeypatch.setattr(c.time,'monotonic',lambda:clock[0])
    def progress(e):
        if e['phase']=='band_finished':clock[0]=2.
    with pytest.raises(CalculationTimeout) as caught:
        compute_modes_auto(model(),[2,20],control=RunControl(progress=progress,max_seconds=1))
    r=caught.value.result
    assert r is not None and np.isnan(r.velocity[1]).all()
    assert not r.diagnostics['accuracy']['converged']
    assert r.run_metadata['control']['max_seconds']==1
