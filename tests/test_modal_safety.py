# SPDX-License-Identifier: GPL-3.0-or-later
"""Modal regression cases for the SRipple 0.6.0 package audit."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.optimize import brentq

import sripple as sr
from sripple import plotting
from sripple.continuum import solve_continuum_modes, verify_modes


def _model():
    return sr.SeabedProfile.from_arrays([10], [150, 400], [375, 1000], [1800, 2000])


def test_comparison_checks_seeds_damping_and_preserves_pick():
    p = _model()
    f = [15, 20, 25]
    modal = sr.compute_modes(p, f, damping=0.02)
    k = modal.complex_wavenumber
    for seed, damping, message in [(k[:, ::-1], 0.02, "order"), (k, 0.021, "Damping")]:
        ref = solve_continuum_modes(p, f, seed, damping=damping, strict=False)
        with pytest.raises(ValueError, match=message):
            plotting.plot_continuum_comparison(modal, ref)
    ref = verify_modes(modal)
    # A rejected continuum root cannot remove the corresponding TLM marker.
    ref.accepted[1, 0] = False
    ref.complex_wavenumber[1, 0] = complex(np.nan, np.nan)
    fig = plotting.plot_continuum_comparison(modal, ref)
    try:
        np.testing.assert_array_equal(fig.axes[0].lines[-1].get_ydata(), modal.predominant()[0])
        assert np.isnan(fig.axes[0].lines[1].get_ydata()[1])
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_check_needs_matching_nonempty_rows_on_every_mesh():
    p = sr.SeabedProfile((), sr.HalfSpace(200, 500, 1800, ds=0.02))
    mesh = sr.MeshOptions(n_pml=12, pml_first_length=0.05)
    check = sr.convergence_check(p, [5, 40], mesh)
    assert not check["valid"]
    assert check["frequency_valid"].tolist() == [False, True]
    assert check["n_pml_plus4"]["extra"].tolist() == [1, 0]
    assert check["n_pml_plus4"]["compared"].tolist() == [0, 1]


@pytest.mark.parametrize("strict", [True, False])
def test_love_cutoff_is_not_a_decaying_branch(strict):
    p = sr.SeabedProfile.from_arrays([12], [150, 350], [375, 875], [1800, 2000])
    cutoff = 2 / (24 * np.sqrt(150.0**-2 - 350.0**-2))
    result = sr.compute_love_modes(p, cutoff * np.array([0.999999, 1.0, 1.000001]), strict=strict)
    assert result.accepted.sum(axis=1).tolist() == [2, 2, 3]
    assert result.diagnostics["frequencies"][1]["cutoff_modes"] == 1
    assert np.all(result.velocity[result.accepted] < 350)


@pytest.mark.parametrize("bad", [True, np.bool_(True), 1 + 2j, np.array([1]), np.nan])
def test_love_rejects_lossy_conversions(bad):
    for kwargs in ({"residual_tolerance": bad}, {"phase_step": bad}, {"max_modes": bad}):
        with pytest.raises(ValueError):
            sr.LoveOptions(**kwargs)
    with pytest.raises(ValueError):
        sr.compute_love_modes(_model(), [10, bad])
    with pytest.raises(ValueError):
        sr.sh_surface_green(_model(), [1], bad)
    with pytest.raises(ValueError):
        sr.sh_surface_green(_model(), [1], 10, damping=bad)


def test_love_controls_and_complex_wavenumbers():
    p = _model()
    opts = sr.LoveOptions(max_root_evaluations=np.float64(9))
    assert type(opts.max_root_evaluations) is int
    assert sr.compute_love_modes(p, np.float32(20), options=opts).accepted.all()
    with pytest.raises(ValueError):
        sr.compute_love_modes(p, np.array([2 + 1j]))
    with pytest.raises(ValueError):
        sr.compute_love_modes(p, [20], strict=1)
    with pytest.raises(ValueError):
        sr.sh_surface_green(p, [True, 2.0], 10)
    assert np.isfinite(sr.sh_surface_green(p, [0.1 + 0.1j], 10)).all()


def test_repeated_love_progress_and_early_phase_budget():
    log = []
    sr.compute_love_modes(_model(), [20, 20, 10, 20], control=sr.RunControl(progress=log.append))
    for stage in ("love_frequency_started", "love_frequency_finished"):
        steps = [e for e in log if e["phase"] == stage]
        assert [(e["index"], e["count"], e["input_index"]) for e in steps] == [(0, 2, 0), (1, 2, 2)]
    log.clear()
    with pytest.raises(sr.LoveError, match="phase-step"):
        sr.compute_love_modes(
            _model(), [500], options=sr.LoveOptions(max_phase_steps=2),
            control=sr.RunControl(progress=log.append),
        )
    assert all(e["phase"] != "love_elastic_root" for e in log)


def test_profile_depth_and_ranked_plot():
    p = _model()
    for depth in (5, 10, np.nan, True):
        with pytest.raises(ValueError, match="max_depth"):
            p.depth_profile(depth)
    z, _ = p.depth_profile(12)
    assert z[-1] == 12 and np.all(np.diff(z) >= 0)
    raw = sr.compute_modes(p, [25, 15, 20, 20], damping=0.02)
    fig, ax = plt.subplots()
    try:
        plotting.plot_modes(raw, ax=ax)
        assert ax.lines[0].get_xdata().tolist() == [15, 20, 25]
        assert plotting._isolated_samples(np.array([np.nan, 4.0, np.nan])) == [1]
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_display_keeps_original_rank_after_speed_sorting():
    p = sr.SeabedProfile.from_arrays(
        [10], [200, 800], [400, 1600], [1800, 1800], ds=[0.025, 0.0063]
    )
    raw = sr.compute_modes(p, [24, 24.5], mesh=sr.MeshOptions(design_frequency_hz=60))
    result = raw.sorted_by_velocity()
    assert result.elastic_rank[0, 3] == 4
    fig, ax = plt.subplots()
    try:
        plotting.plot_modes(result, ax=ax)
        np.testing.assert_array_equal(ax.lines[3].get_ydata(), raw.velocity[:, 3])
    finally:
        plt.close(fig)


def test_love_plot_preserves_gaps_and_shows_zero_loss():
    p = sr.SeabedProfile.from_arrays([5, 3], [600, 150, 400], [1500, 900, 1200], [2100, 1800, 2000])
    r = sr.compute_love_modes(p, [0.1, 0.5, 1, 10, 20, 30])
    with pytest.raises(ValueError, match="linear"):
        plotting.plot_love_modes(r, attenuation_scale="log")
    fig = plotting.plot_love_modes(r)
    try:
        mask = np.ma.getmaskarray(fig.axes[2].collections[0].get_array())
        np.testing.assert_array_equal(mask.ravel(), ~r.accepted.T.ravel())
        assert fig.axes[0].get_xlim() == fig.axes[2].get_xlim()
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_elastic_reference_usage_matches_actual_work():
    p = _model()
    ref = sr.elastic_reference(p, [10])
    with pytest.raises(ValueError, match="reference does not match"):
        sr.compute_modes(p, [20], reference=ref)
    for damping in [0, 0.02]:
        result = sr.compute_modes(p, [10], reference=ref, damping=damping)
        assert result.run_metadata["settings"]["elastic_reference_used"] == bool(damping)


@pytest.mark.parametrize("solver", ["auto", "reduced"])
@pytest.mark.parametrize("count", [1, 3])
def test_reduced_long_wave_uses_original_pencil(solver, count):
    # The 8 cm layers are identical to the substrate. The exact Rayleigh
    # pole with equal P and S loss scales as (1 - 2iD)^(-1/2).
    r = brentq(
        lambda t: (2 - t*t)**2 - 4*np.sqrt((1 - t*t)*(1 - (200*t/1600)**2)),
        0.5, 0.999999,
    )
    p = sr.SeabedProfile.from_arrays(
        [0.08] * count, [200] * (count + 1), [1600] * (count + 1),
        [1800] * (count + 1), ds=[0.02] * (count + 1),
    )
    for f in ([0.05], [0.05, 0.2, 1., 40.]):
        r0 = sr.compute_modes(p, f, damped_solver=solver, strict=True)
        dense = sr.compute_modes(p, f, damped_solver="dense", strict=True)
        expected = 2*np.pi*f[0] / (200*r*np.sqrt(1 - 0.04j))
        assert r0.complex_wavenumber[0, 0].real == pytest.approx(expected.real, rel=1e-5)
        assert r0.attenuation[0, 0] == pytest.approx(expected.imag, rel=1e-4, abs=0)
        np.testing.assert_allclose(r0.amplitude["uz"][0], dense.amplitude["uz"][0], rtol=1e-4)

