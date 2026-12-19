"""Regressions for speed ordering, damping and guarded sparse corrections."""

import sys
from pathlib import Path
import numpy as np
import pytest
import sripple as sr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import notebook_helpers as ui


def profile(loss=0.07):
    return sr.SeabedProfile.from_arrays(
        [10.0], [200.0, 800.0], [400.0, 1600.0], [1800.0, 1800.0], dp=[loss] * 2, ds=[loss] * 2
    )


def test_two_step_correction_and_rejection(tmp_path):
    p = profile()
    f = [20.0, 10.0, 23.0, 20.0]
    a = sr.compute_modes(p, f, vmax=290.0)
    b = sr.compute_modes(p, f, damped_solver="sparse", vmax=290.0)
    d = b.diagnostics
    assert d["sparse_stages"][0] == 2 and d["sparse_used"][0]
    assert d["sparse_fallback_reason"][1] == "neighbour_gap"
    np.testing.assert_array_equal(
        d["sparse_fallback_reason"] != "", d["sparse_fallback"].astype(bool)
    )
    np.testing.assert_allclose(a.complex_wavenumber, b.complex_wavenumber, rtol=1.0e-7)
    for key in a.amplitude:
        np.testing.assert_allclose(a.amplitude[key], b.amplitude[key], rtol=1.0e-5, atol=1.0e-19)
    b.save(tmp_path / "s.spm")
    c = sr.load_result(tmp_path / "s.spm")
    np.testing.assert_array_equal(
        c.diagnostics["sparse_fallback_reason"], d["sparse_fallback_reason"]
    )


@pytest.mark.parametrize("kk", [False, True])
def test_parallel_reference_cache(kk):
    p = profile(0.01)
    if kk:
        p = p.convert_damping_model("kjartansson", 20.0)
    f = [12.0, 4.0, 4.0, 8.0]
    cache = sr.ElasticReferenceCache()
    mesh = sr.MeshOptions.for_profile(p, f)
    ref = cache.get_or_build(p, f, mesh, n_jobs=2)
    assert cache.get_or_build(p, f, mesh, n_jobs=1) is ref
    with pytest.raises(ValueError, match="n_jobs"):
        cache.get_or_build(p, f, mesh, n_jobs=0)
    a = sr.compute_modes(p, f, mesh=mesh, n_jobs=1)
    b = sr.compute_modes(p, f, mesh=mesh, reference=ref, n_jobs=2)
    np.testing.assert_allclose(a.complex_wavenumber, b.complex_wavenumber, rtol=1.0e-10)
    for key in a.amplitude:
        np.testing.assert_allclose(a.amplitude[key], b.amplitude[key], rtol=1.0e-8, atol=1.0e-20)


@pytest.mark.parametrize("func", [sr.synthetic_vertical_records, sr.synthetic_sensor_records])
def test_mixed_profile_identifies_missing_damping(func):
    p = sr.SeabedProfile(
        (sr.Layer(10.0, 200.0, 400.0, 1800.0),),
        sr.HalfSpace(800.0, 1600.0, 1800.0, dp=0.01, ds=0.01),
    )
    with pytest.raises(ValueError, match="Missing dp/ds in layer 1"):
        func(p, [5.0], [10.0])


def test_mode_order_does_not_relabel_a_physical_branch(tmp_path):
    p = sr.SeabedProfile.from_arrays(
        [10.0],
        [200.0, 800.0],
        [400.0, 1600.0],
        [1800.0, 1800.0],
        dp=[0.025, 0.0063],
        ds=[0.025, 0.0063],
    )
    f = [37.35, 37.25, 37.35]
    r = ui.run_modes(
        p,
        f,
        accuracy_checks=False,
        preview_mesh=sr.MeshOptions.for_profile(
            p, [60.0], design_frequency_hz=60.0, n_pml=62, pml_growth=1.25
        ),
    )
    t = sr.track_branches(r, options=sr.TrackingOptions(max_depth=2))
    d = t.diagnostics["branch_tracking"]
    assert any("speed_order" in h["reasons"] for h in d["refinement"])
    hz, v, a, ids = ui._speed_columns(t)
    assert np.all(v[:, 4] <= v[:, 5])
    assert ids[0, 4] == ids[-1, 5] and ids[0, 5] == ids[-1, 4]
    assert a[0, 4] < a[0, 5] and a[-1, 4] > a[-1, 5]
    for j, x, u, b, label in ui._segments(t, None, "speed"):
        if j in (4, 5):
            assert np.count_nonzero(np.isnan(x)) == 1
            np.testing.assert_equal(u[np.isfinite(x)], v[:, j])
            np.testing.assert_equal(b[np.isfinite(x)], a[:, j])
    with pytest.raises(ValueError, match="PLOT_MODE_ORDER"):
        list(ui._segments(t, None, "wrong"))
    ui.export_modes(t, tmp_path, allow_unchecked=True)
    assert (tmp_path / "speed_ranks.csv").exists()
    np.testing.assert_array_equal(r.complex_wavenumber, t.complex_wavenumber)
