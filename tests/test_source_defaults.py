"""Regression checks for the public waveform defaults and notebook notices."""
import inspect
from pathlib import Path
import sys
import warnings

import numpy as np
import pytest
import sripple as sr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import simulation_helpers as sim
import notebook_helpers as ui


def ricker(**settings):
    return sr.prepare_source("ricker", record_duration=8., sample_interval=.001,
                             max_frequency=150., frequency=1/.03, center_time=.05,
                             peak_force=2000., **settings)


def notices(monkeypatch, source, *, distance=20., loss=.02, law="hysteretic"):
    shown = []
    monkeypatch.setattr(ui, "notice", lambda text, kind: shown.append((text, kind)))
    p = sr.SeabedProfile.from_arrays([], [200.], [400.], [1800.], ds=[loss], dp=[loss],
                                     damping_model=law, reference_frequency_hz=20.)
    groups = [dict(type="vertical_displacement", x_m=[distance])]
    messages = sim.sampling_notes(p, groups, source)
    assert messages == [item[0] for item in shown]
    return " ".join(t for t, kind in shown if kind == "warning")


def test_full_source_band_and_transform():
    s = ricker()
    np.testing.assert_array_equal(s.active_frequencies, np.arange(1, 1201)/8)
    assert s.metadata["taper_fraction"] == s.metadata["amplitude_floor"] == 0.
    assert s.spectrum[0] == 0 and np.all(s.spectrum[s.frequency > 150.] == 0)
    f = s.active_frequencies
    exact = 2000 * .06 / np.sqrt(np.pi) * (.03*f)**2 * np.exp(-(.03*f)**2 + 2j*np.pi*f*.05)
    np.testing.assert_allclose(s.spectrum[s.active], exact, atol=1e-7, rtol=2e-8)
    old = ricker(taper_fraction=.1, amplitude_floor=.0001)
    np.testing.assert_array_equal(old.active_frequencies, np.arange(2, 953)/8)


def test_periodic_and_ormsby_have_exact_support():
    np.testing.assert_array_equal(sr.prepare_source("sinusoid", frequency=8.).active_frequencies, [8.])
    np.testing.assert_array_equal(sr.prepare_source("ormsby", ormsby_corners=(2,4,10,14)).active_frequencies,
                                  np.arange(2.5, 14., .5))
    def custom(t):
        return np.sin(2*np.pi*8*t) + 1.e-8*np.cos(2*np.pi*18*t)
    assert 18. in sr.prepare_source("custom", custom=custom, custom_periodic=True).active_frequencies


def test_time_limit_opt_in():
    for fn in (sim.run_simulation, sim.tighter_check, ui.run_spectra):
        assert inspect.signature(fn).parameters["max_seconds"].default is None
    params = inspect.signature(sim.run_simulation).parameters
    assert [params[k].default for k in ("rtol","max_refine","max_samples")] == [1e-4,10,2000000]


def test_bandwidth_warning_without_filtering(monkeypatch):
    with pytest.warns(UserWarning, match="Insufficient frequency range") as recorded:
        src = sr.prepare_source(frequency=18., max_frequency=24.)
    assert len(recorded) == 1
    assert src.metadata["omitted_peak_fraction"] > .1
    assert src.active_frequencies[-1] == 24.
    assert "MAX_FREQUENCY_HZ" in notices(monkeypatch, src)


def test_default_example_is_quiet(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        src = sr.prepare_source()
    assert len(src.active_frequencies) == 48
    assert not notices(monkeypatch, src)


def test_large_job_and_weak_damping_notices(monkeypatch):
    assert "Potentially expensive" in notices(monkeypatch, ricker())
    # At .5 Hz Kelvin-Voigt loss is only 1/40 of its value at 20 Hz.
    assert "Potentially expensive" in notices(monkeypatch, sr.prepare_source(),
                                               law="kelvin_voigt", loss=.001)


def test_wraparound_and_periodic_exemption(monkeypatch):
    assert "RECORD_DURATION_S" in notices(monkeypatch, sr.prepare_source(), distance=600.)
    assert "RECORD_DURATION_S" not in notices(monkeypatch, sr.prepare_source("sinusoid"), distance=600.)
