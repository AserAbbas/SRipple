"""A damped branch near its elastic onset can be sensitive to half-space spacing."""

import warnings

import numpy as np
import pytest

import sripple as sr


def profile():
    return sr.SeabedProfile.from_arrays(
        [10.], [200., 800.], [400., 1600.], [1800.] * 2,
        dp=[.025, .0063], ds=[.025, .0063],
    )


def test_weak_decay_warning_is_aggregated_and_non_destructive():
    p = profile()
    f = [35.140625, 35.140625]
    with pytest.warns(UserWarning, match="Weak half-space decay.*35.140625 Hz") as emitted:
        raw = sr.compute_modes(p, f)
    assert len(emitted) == 1
    assert raw.weakly_decaying()[:, -1].all()
    assert np.isfinite(raw.attenuation[:, -1]).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        silent = sr.compute_modes(p, f, warn_weak_decay=False)
    np.testing.assert_array_equal(raw.complex_wavenumber, silent.complex_wavenumber)
    with pytest.raises(ValueError, match="warn_weak_decay"):
        sr.compute_modes(p, f, warn_weak_decay="False")


def test_weak_decay_is_not_proof_of_inaccuracy():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Weak half-space decay.*")
        verified = sr.compute_modes_auto(profile(), [35.140625], amplitudes=False, strict=True)
    assert verified.weakly_decaying()[0, -1]
    # Independent traction/displacement propagator in verification/check_exchanges.py.
    assert verified.velocity[0, -1] == pytest.approx(915.76471, rel=1e-5)
    assert verified.attenuation[0, -1] == pytest.approx(.07548767137, rel=1e-5)


def test_inserted_branch_start_refines_halfspace_only(tmp_path):
    raw = sr.compute_modes(profile(), [35.5, 35., 35.5])
    before = raw.complex_wavenumber.copy()
    tracked = sr.track_branches(raw, options=sr.TrackingOptions(max_depth=6))
    d = tracked.diagnostics["branch_tracking"]
    start, = d["seed_starts"]
    assert start["upper_hz"] == 35.140625
    assert start["velocity_m_s"] == pytest.approx(915.76471, rel=1e-5)
    assert start["attenuation_np_m"] == pytest.approx(.07548767137, rel=1e-5)
    assert not start["mesh_checked"]
    assert any(item.get("local_pml_growth") == 1.25 for item in d["refinement"])
    np.testing.assert_array_equal(before, tracked.complex_wavenumber)
    tracked.save(tmp_path/"new.spm")
    assert sr.load_result(tmp_path/"new.spm").diagnostics["branch_tracking"]["refinement"] == d["refinement"]


def test_inserted_mesh_obeys_dof_limit():
    p = profile()
    f = [35., 35.5]
    m = sr.MeshOptions.for_profile(p, f)
    from dataclasses import replace
    limit = sr.compute_modes(p, f, mesh=m).n_dof
    raw = sr.compute_modes(p, f, mesh=replace(m, max_dof=limit))
    d = sr.track_branches(raw).diagnostics["branch_tracking"]
    assert d["refinement"][0]["action"] == "mesh_limit"
    assert not d["extra_frequencies"].size
    assert d["seed_starts"][0]["upper_hz"] == 35.5
