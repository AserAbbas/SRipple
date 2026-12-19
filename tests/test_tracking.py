"""Regression checks for frequency continuation and its separation from rank."""
from dataclasses import replace
import numpy as np
import pytest

import sripple as sr
from sripple.tracking import _Row, _match


@pytest.fixture(scope='module')
def raw():
    p = sr.SeabedProfile.from_arrays([10.], [200.,800.], [400.,1600.], [1800.,1800.],
                                     dp=[.025,.0063], ds=[.025,.0063])
    return sr.compute_modes(p, [37.5, 24.5, 24., 37., 24.], strict=True,
                            mesh=sr.MeshOptions(design_frequency_hz=60., max_dof=1200))


def test_rank_exchanges_and_archive(raw, tmp_path):
    r = sr.track_branches(raw, options=sr.TrackingOptions(max_depth=1))
    assert 'branch_tracking' not in raw.diagnostics
    d = r.diagnostics['branch_tracking']
    ids = d['branch_id']
    for name in ['velocity', 'attenuation', 'frequency', 'elastic_rank', 'tracking_ok']:
        np.testing.assert_array_equal(getattr(r,name), getattr(raw,name))
    for sensor in raw.amplitude:
        np.testing.assert_array_equal(r.amplitude[sensor],raw.amplitude[sensor])
    assert 24.25 in d['extra_frequencies'] and 37.25 in d['extra_frequencies']
    assert ids[1,4] == ids[2,3] != ids[2,4] == ids[1,3]
    assert ids[0,5] == ids[3,4] != ids[3,5] == ids[0,4]
    np.testing.assert_array_equal(ids[2], ids[-1])
    assert (ids[~np.isfinite(r.velocity)] == -1).all()
    for j, f, v, a, m in sr.branch_curves(r):
        assert (np.diff(f)>0).all()
    sorted_r = r.sorted_by_velocity()
    assert sorted_r.diagnostics['branch_tracking']['branch_id'][2,3] == ids[2,4]
    np.testing.assert_array_equal(sr.track_branches(sorted_r, options=sr.TrackingOptions(max_depth=1))
                                  .diagnostics['branch_tracking']['branch_id'],
                                  sorted_r.diagnostics['branch_tracking']['branch_id'])
    r.save(tmp_path/'t.spm')
    saved = sr.load_result(tmp_path/'t.spm').diagnostics['branch_tracking']
    for key, a in d['samples'].items():
        np.testing.assert_array_equal(a, saved['samples'][key])


def test_budget_and_no_bridging(raw):
    limited = sr.track_branches(raw, options=sr.TrackingOptions(max_extra=1))
    diag = limited.diagnostics['branch_tracking']
    assert len(diag['extra_frequencies']) == 1
    assert any(h['action']=='budget_limit' for h in diag['refinement'])
    trk = raw.tracking_ok.copy()
    trk[1] = False
    split = sr.track_branches(replace(raw, tracking_ok=trk), options=sr.TrackingOptions(max_depth=0))
    ids = split.diagnostics['branch_tracking']['branch_id']
    assert (ids[1]==-1).all()
    assert ids[2,0] != ids[3,0]


def test_overlap_phase_invariance_ambiguity_and_complex_distance():
    opt = sr.TrackingOptions()
    def row(k, shapes):
        return _Row(10., np.arange(2), np.arange(2), np.array(k), np.asarray(shapes),
                    np.array(['ok','ok']), True, False)
    a = row([1+.01j,1+.12j], np.eye(2))
    b = row(a.k[::-1], a.shapes[::-1]*np.exp(.93j))
    links, reasons = _match(a,b,opt)
    assert links[0][0]==1 and links[0][1]==pytest.approx(1.) and 'rank' in reasons
    same = row([1.,1.], [[1.,0.],[1.,0.]])
    assert not _match(same,same,opt)[0]
    different_loss = row(a.k,same.shapes)
    assert _match(different_loss,replace(different_loss,k=a.k[::-1]),opt)[0][0][0] == 1
    assert not _match(same,replace(same,shapes=np.zeros((2,2))),opt)[0]


def test_auto_and_water():
    p = sr.SeabedProfile.from_arrays([], [200], [1500], [1800], water_depth=3.)
    r = sr.compute_modes_auto(p, [10.,11.], amplitudes=False, strict=True)
    b = sr.track_branches(r,options=sr.TrackingOptions(max_step=1.e-9,max_extra=1))
    d = b.diagnostics['branch_tracking']
    assert d['samples']['mesh_checked'].all()
    assert len(d['extra_frequencies'])==1 and not b.amplitude
    assert b.diagnostics['accuracy']['converged']


def test_control(raw):
    with pytest.raises(sr.CalculationCancelled):
        sr.track_branches(raw, control=sr.RunControl(cancel=lambda: True))


@pytest.mark.parametrize('kw', [dict(min_mac=1.1), dict(max_step=0), dict(max_extra=True),
                                dict(max_depth=-1), dict(samples_per_layer=3), dict(min_step_hz=np.nan)])
def test_bad_options(kw):
    with pytest.raises(ValueError):
        sr.TrackingOptions(**kw)


def test_resolve_new_mode_start_without_extrapolation(tmp_path):
    p = sr.SeabedProfile.from_arrays([10.], [200.,800.], [400.,1600.], [1800.,1800.],
                                     dp=[.025,.0063], ds=[.025,.0063])
    f = [24., 23.9375]
    mesh = sr.MeshOptions.for_profile(p, [60.], n_pml=62, pml_growth=1.25,
                                      design_frequency_hz=60.)
    raw = sr.compute_modes(p, f, mesh=mesh, strict=True)
    old = sr.track_branches(raw, options=sr.TrackingOptions(refine_count_changes=False))
    assert len(old.diagnostics["branch_tracking"]["extra_frequencies"]) == 1
    result = sr.track_branches(raw, options=sr.TrackingOptions(max_depth=3))
    d = result.diagnostics["branch_tracking"]
    assert len(d["seed_starts"]) == 1
    item = d["seed_starts"][0]
    assert item["lower_hz"] == 23.96875
    assert item["upper_hz"] == 23.9765625
    assert item["velocity_m_s"] == pytest.approx(672.945, abs=.05)
    assert item["attenuation_np_m"] == pytest.approx(.091329, abs=.00001)
    assert not item["mesh_checked"]
    np.testing.assert_array_equal(raw.complex_wavenumber, result.complex_wavenumber)
    result.save(tmp_path/"tracked.spm")
    assert sr.load_result(tmp_path/"tracked.spm").diagnostics["branch_tracking"]["seed_starts"] == [item]


def test_new_seed_failure_cannot_break_or_bridge_surviving_modes():
    from sripple.tracking import _failed_new_seed
    opt = sr.TrackingOptions()
    def make(f, n):
        return _Row(f, np.arange(n), np.arange(n), np.array([2., 1.][:n])*f,
                    np.eye(2)[:n], np.array(["ok"]*n), False, False)
    a, m, b = make(10., 1), make(11., 2), make(12., 2)
    links, _ = _match(a, b, opt)
    assert _failed_new_seed(a,m,b,links,opt) is None
    m.shapes[1] = 0.
    m.status[1] = "no"
    reason = _failed_new_seed(a, m, b, links, opt)
    assert reason["frequency"] == 11. and reason["elastic_rank"] == 1
    assert _failed_new_seed(a,replace(m, requested=True),b,links,opt) is None
    m.shapes[0] = 0.
    assert _failed_new_seed(a,m,b,links,opt) is None
    with pytest.raises(ValueError, match="refine_count_changes"):
        sr.TrackingOptions(refine_count_changes="False")
