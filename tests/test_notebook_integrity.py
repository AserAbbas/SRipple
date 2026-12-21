# SPDX-License-Identifier: GPL-3.0-or-later
"""Check native run integrity, cache-independent input rules and visible data."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

import sripple as sr
from sripple.notebook import simulation as sim


def _survey():
    profile = sr.SeabedProfile((), sr.HalfSpace(np.int64(200), 400, 1800, dp=0., ds=0.))
    groups = [{'type': 'vertical_displacement', 'x_m': [2., 4., 6.], 'depth_m': 5.}]
    source = sr.prepare_source('sinusoid', frequency=8.)
    return profile, groups, source


@pytest.mark.parametrize('damage', ['depth_hash', 'all_depths', 'changed_z', 'missing_hashes'])
def test_incomplete_native_depths_never_become_surface_data(tmp_path, damage):
    run = sim.run_simulation(*_survey(), source_depth_m=3.)
    sim.export_simulation(run, tmp_path)
    path = tmp_path / 'simulation_records.npz'
    settings = tmp_path / 'simulation_settings.json'
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    meta = json.loads(settings.read_text(encoding='utf-8'))
    if damage == 'all_depths':
        arrays.pop('group_0_depth_m')
        meta.pop('source_depth_m')
        meta['array_sha256'].pop('group_0_depth_m')
    elif damage == 'depth_hash':
        meta['array_sha256'].pop('group_0_depth_m')
    elif damage == 'changed_z':
        arrays['group_0_depth_m'][1] = 0.
    else:
        meta.pop('array_sha256')
    np.savez(path, **arrays)
    settings.write_text(json.dumps(meta), encoding='utf-8')
    for strict in (True, False):
        with pytest.raises(sr.WaveformExportError, match='depth|checksum'):
            sr.export_waveforms(tmp_path, formats='csv', strict=strict)
    assert not list(tmp_path.rglob('*.csv'))


def test_warm_cache_and_cold_run_require_same_real_controls():
    survey = _survey()
    cache = sim.ResponseCache()
    sim.run_simulation(*survey, cache=cache)
    for option in ({'rtol': np.complex128(1.e-4 + 2j)}, {'max_samples': np.array([2000000])},
                   {'max_seconds': True}, {'max_refine': np.array(10)}):
        for stored in (cache, None):
            with pytest.raises(ValueError, match=next(iter(option))):
                sim.run_simulation(*survey, cache=stored, **option)
    assert sim.run_simulation(*survey, cache=cache)['reused_frequencies'] > 0


@pytest.mark.parametrize('single', [True, False])
def test_visible_receiver_and_nonzero_pixel_width(single):
    x = np.array([4.]) if single else np.array([2., 4., 6., 8.])
    t = np.arange(20) * .005
    data = np.sin(40 * t[:, None]) * x
    channel = {"time_s": t, "traces": data, "x_m": x, "label": "Vertical", "unit": "m", "component": "uz"}
    limits = None if single else [3.99, 4.01]
    figure = sim.plot_waterfall(channel, max_traces=1, position_limits=limits)
    try:
        left, right = figure.axes[:2]
        assert len(left.lines) == 1
        trace_x = left.lines[0].get_xdata()
        assert trace_x[0] == pytest.approx(4.)
        assert np.all((trace_x >= left.get_xlim()[0]) & (trace_x <= left.get_xlim()[1]))
        pixels = right.collections[0]
        assert np.ptp(pixels.get_coordinates()[:, :, 0]) > 0
        np.testing.assert_array_equal(pixels.get_array().reshape(data.shape), data)
    finally:
        plt.close(figure)
