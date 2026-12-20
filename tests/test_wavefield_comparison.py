"""Numerical and interface checks for the layered decomposition."""
import numpy as np
import pytest

import sripple as sr
from sripple import decomposition as dc


def model(vs):
    return sr.SeabedProfile.from_arrays([2., 4., 8.], vs, [360., 1000., 1400., 1400.], [1800.]*4)


def test_near_axis_pair_at_16_hz():
    p = model([80, 120, 180, 360])
    r = np.array([.12, .25, .5, 1., 2., 4., 10., 20.])*6.04376
    a = sr.decompose_wavefield(p, 16., r, contour="elastic", retry=False)
    assert a.receiver_accepted.all() and not a.retried.any()
    assert a.closure_error[0] < 1e-5
    assert abs(a.additional_poles[0,0]/a.total[0,0]) > .1
    np.testing.assert_allclose(a.reconstructed, a.total, rtol=1e-5)
    # Independent receiver grouping should give the same local result.
    b = sr.decompose_wavefield(p, 16., r[[0,3,5]], contour="elastic")
    np.testing.assert_allclose(b.total, a.total[:,[0,3,5]], rtol=1e-5)
    np.testing.assert_allclose(b.additional_poles, a.additional_poles[:,[0,3,5]],
                               atol=1e-5*np.abs(a.total).max())


def test_mode_selection_and_direct_solution():
    p = model([180, 120, 180, 360])
    r = np.array([2., 2.5, 1., 1.5])*2.5336
    a = sr.decompose_wavefield(p, 50., r, contour="elastic")
    before = a.total.copy()
    full = a.compare_wavefields()
    five = a.compare_wavefields(5)
    assert isinstance(five, sr.WavefieldComparison)
    assert full.modes_used[0] == 9 and five.modes_used[0] == 5
    np.testing.assert_array_equal(five.direct, before)
    np.testing.assert_array_equal(full.rayleigh, a.rayleigh)
    np.testing.assert_allclose(five.rayleigh+five.omitted_rayleigh, a.rayleigh)
    np.testing.assert_array_equal(five.rayleigh_plus_branches, five.rayleigh+a.branch_sum)
    np.testing.assert_array_equal(a.compare_wavefields(1).rayleigh, a.fundamental)
    assert np.linalg.norm(five.omitted_rayleigh) > .05*np.linalg.norm(a.rayleigh)
    def velocity(z):
        angle = np.angle(z[0,1]*np.conj(z[0,0])) % (2*np.pi)
        return 2*np.pi*50*(r[1]-r[0])/angle
    np.testing.assert_allclose([velocity(z) for z in (full.rayleigh,full.rayleigh_plus_branches,
                                                      full.direct)], [166.4,139.8,142.4], atol=.2)
    for n in (0, -1, 1.5, True, np.bool_(False), '2'):
        with pytest.raises(ValueError):
            a.compare_wavefields(n)


def test_receiver_checks_and_duplicate_inputs():
    p = sr.SeabedProfile.from_arrays([], [200], [400], [1800])
    a = sr.decompose_wavefield(p, [20,10,20], [2,20,2,5])
    assert a.receiver_accepted.shape == (3,4)
    np.testing.assert_array_equal(a.receiver_accepted.all(1),a.accepted)
    np.testing.assert_array_equal(a.receiver_closure_error.max(1),a.closure_error)
    np.testing.assert_array_equal(a.receiver_quadrature_error.max(1),a.quadrature_error)
    np.testing.assert_array_equal(a.compare_wavefields(5).modes_used,[1,1,1])
    np.testing.assert_array_equal(a.receiver_closure_error[:,0],a.receiver_closure_error[:,2])
    np.testing.assert_allclose(a.receiver_closure_error,abs(a.residual/a.total),atol=1e-14)


@pytest.mark.parametrize("reason", ["limit", "failed", "persistent"])
def test_offset_retries_keep_order_and_never_mask_failure(monkeypatch, reason):
    p = sr.SeabedProfile.from_arrays([], [200], [400], [1800])
    offsets = [22.,1.,12.,1.,30.,4.]
    ref = sr.decompose_wavefield(p, 20., offsets)
    solver = dc._one
    def forced(profile, f, r, *args):
        if reason == "limit" and len(r)>2:
            raise dc._GridLimit("forced grid limit")
        result = solver(profile,f,r,*args)
        if reason=="persistent" or (reason=="failed" and len(r)>2):
            result[-1][r==1.] = .5
        return result
    monkeypatch.setattr(dc,"_one",forced)
    if reason=="persistent":
        with pytest.raises(sr.DecompositionError,match="1 m"):
            sr.decompose_wavefield(p,20.,offsets)
        with pytest.warns(RuntimeWarning):
            a=sr.decompose_wavefield(p,20.,offsets,strict=False)
        np.testing.assert_array_equal(a.receiver_accepted[0],np.array(offsets)!=1.)
        assert not a.accepted[0]
    else:
        a=sr.decompose_wavefield(p,20.,offsets)
        assert a.accepted.all()
    np.testing.assert_array_equal(a.retried[0],np.ones(6,bool) if reason=="limit" else np.array(offsets)==1.)
    np.testing.assert_allclose(a.total,ref.total,rtol=1e-6)
    np.testing.assert_allclose(a.rayleigh_modes[0],ref.rayleigh_modes[0])
    np.testing.assert_allclose(a.branch_sum,ref.branch_sum,rtol=1e-5,atol=1e-18)


@pytest.mark.parametrize("case,f,offsets", [
    (1,58.,[1.,2.,1.5,2.5]),
    (2,44.82446879289309,[1.,2.,1.5,2.5]),
    (2,52.954847770310664,[.5,1.,1.5]),
])
def test_narrow_elastic_peaks(case,f,offsets):
    p = model([80,120,180,360] if case==1 else [180,120,180,360])
    lam = 2*np.pi/dc._modes(p,f,0)[0].real
    out = sr.decompose_wavefield(p,f,lam*np.array(offsets),contour="elastic")
    assert out.receiver_accepted.all()
    assert out.closure_error[0]<1e-4 and out.quadrature_error[0]<1e-4
