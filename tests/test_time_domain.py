"""Time-domain conversion: moveout and pre-arrival energy."""
import numpy as np
import pytest

from sripple import (
    SeabedProfile,
    ricker_spectrum,
    synthetic_vertical_records,
    to_time_domain,
)


def test_traces_move_out():
    prof = SeabedProfile.from_arrays([20.0], [300, 300], [1700, 1700], [1900, 1900], water_depth=50)
    f = np.arange(1.0, 40.01, 1.0)
    offs = np.array([30.0, 60.0, 90.0])
    U = synthetic_vertical_records(prof, f, offs, damping=0.02, n_k=3000)
    t, x = to_time_domain(U, f, ricker_spectrum(f, 15.0), delay=0.1)
    tpk = t[np.argmax(np.abs(x), axis=0)]
    assert np.all(np.diff(tpk) > 0)                     # later at larger offsets
    v_app = np.diff(offs) / np.diff(tpk)
    assert np.all((v_app > 200) & (v_app < 320))        # Scholte wave just below Vs = 300 m/s


def test_rejects_nonuniform_grid():
    with pytest.raises(ValueError):
        to_time_domain(np.ones((3, 2)), np.array([1.0, 2.0, 4.0]))


@pytest.mark.slow
def test_no_energy_before_wavelet_onset():
    """Energy before the source wavelet starts (delay - 1.2 / f_peak) must be
    negligible at every offset. The Ricker wavelet is zero phase, so this is
    a practical check, not strict causality, and damping (constant D) is a
    narrow-band loss model rather than a causal attenuation law."""
    prof = SeabedProfile.from_arrays([20.0], [300, 300], [1700, 1700], [1900, 1900], water_depth=50)
    f = np.arange(1.0, 40.01, 1.0)
    offs = np.array([5.0, 30.0, 90.0])
    U = synthetic_vertical_records(prof, f, offs, damping=0.02)
    t, x = to_time_domain(U, f, ricker_spectrum(f, 12.0), delay=0.25)
    pre = t < 0.25 - 1.2 / 12.0
    assert np.abs(x[pre]).max() < 0.01 * np.abs(x).max()
