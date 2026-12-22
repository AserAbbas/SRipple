# SPDX-License-Identifier: GPL-3.0-or-later
"""Sampled vertical force sources and transform-consistent record formation.

Continuous spectra use S(f)=integral s(t) exp(+2 pi i f t) dt, matching
sripple's exp(-i omega t) convention. Source previews retain both requested
and actually used (zero-DC, bandlimited) force arrays. No point-source DC
static solution is silently invented. The time record is periodic in T.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from ._waveform_checks import (
    finite_scalar,
    integer_limit,
    positive_scalar,
    real_coordinates,
)

SOURCE_KINDS = (
    "ricker",
    "sine_burst",
    "sinusoid",
    "gaussian_derivative",
    "chirp",
    "ormsby",
    "custom",
)


@dataclass(frozen=True)
class SampledSource:
    """Sampled force and transform data returned by prepare_source.

    Attributes
    ----------
    time : ndarray, shape (nt,)
        Time samples, seconds.
    requested_force, force : ndarray, shape (nt,)
        Requested and actually used real force, N. The latter is DC-free,
        bandlimited and normalized to peak_force after filtering.
    frequency : ndarray, shape (nt//2+1,)
        Nonnegative Fourier frequencies, Hz.
    spectrum : complex ndarray
        Used force spectrum in N s, S(f)=integral F(t)*exp(+2*pi*i*f*t) dt.
    active : bool ndarray
        Nonzero spectral bins requiring mechanical response solves.
    metadata : dict
        Sampling, filtering, timing and periodicity information.
    kind : str
        Selected waveform family.
    active_frequencies, dt, duration, peak_frequency, periodic
        Convenience properties: solved Hz values, time step (s), record period
        (s), largest spectral bin (Hz), and declared periodic-source status.

    Notes
    -----
    Arrays are read-only. Fourier synthesis is periodic even for pulse sources.
    """

    kind: str
    time: np.ndarray
    requested_force: np.ndarray
    force: np.ndarray
    frequency: np.ndarray
    spectrum: np.ndarray
    active: np.ndarray
    metadata: dict

    def __post_init__(self):
        for a in (
            self.time,
            self.requested_force,
            self.force,
            self.frequency,
            self.spectrum,
            self.active,
        ):
            a.setflags(write=False)

    @property
    def active_frequencies(self):
        return self.frequency[self.active]

    @property
    def dt(self):
        return float(self.metadata["sample_interval_s"])

    @property
    def duration(self):
        return float(self.metadata["record_duration_s"])

    @property
    def peak_frequency(self):
        return float(self.frequency[np.argmax(abs(self.spectrum))])

    @property
    def periodic(self):
        return bool(self.metadata["periodic_source"])


def _source_kind(kind, custom_periodic):
    if not isinstance(custom_periodic, (bool, np.bool_)):
        raise ValueError("custom_periodic must be True or False")
    kind = str(kind).strip().lower().replace("-", "_")
    aliases = {
        "sinusoidal": "sinusoid",
        "sine": "sinusoid",
        "ricker_wavelet": "ricker",
        "first_derivative_gaussian": "gaussian_derivative",
    }
    kind = aliases.get(kind, kind)
    if kind not in SOURCE_KINDS:
        raise ValueError("Choose a source kind from " + ", ".join(SOURCE_KINDS))
    return kind


def _last_bin(max_frequency, n, sample_interval):
    # Work in Fourier bin numbers to include decimal endpoints that round
    # differently in rfftfreq. The allowance is only a few arithmetic ulps.
    cutoff = max_frequency * (n * sample_interval)
    return int(np.floor(cutoff + 4 * np.spacing(cutoff)))


def _sample_count(
    record_duration,
    sample_interval,
    max_frequency,
    center_time,
    taper_fraction,
    amplitude_floor,
):
    """Check the time grid and filtering limits before allocating arrays."""
    n = int(round(record_duration / sample_interval))
    if (
        n < 8
        or n % 2
        or not np.isclose(n * sample_interval, record_duration, rtol=1e-10, atol=1e-12)
    ):
        raise ValueError(
            f"record_duration / sample_interval = {record_duration / sample_interval:g}. This must be an even integer >= 8. Adjust duration or dt, e.g. 2 s / 0.005 s = 400."
        )
    if not 0 < max_frequency < 0.5 / sample_interval:
        raise ValueError(
            f"max_frequency = {max_frequency:g} Hz must be below the time-sampling Nyquist frequency ({0.5 / sample_interval:g} Hz). Lower max_frequency or decrease sample_interval."
        )
    if not np.isfinite(center_time) or not 0 <= center_time < record_duration:
        raise ValueError("center_time must lie inside the record")
    if not np.isfinite(taper_fraction) or not 0 <= taper_fraction < 1:
        raise ValueError("taper_fraction must be in [0,1)")
    if not np.isfinite(amplitude_floor) or not 0 <= amplitude_floor < 1:
        raise ValueError("amplitude_floor must be in [0,1)")
    if _last_bin(max_frequency, n, sample_interval) < 1:
        raise ValueError(
            "Record is too short to contain a nonzero frequency below max_frequency"
        )
    return n


def _ormsby(f, ormsby_corners, center_time, n, sample_interval, parameters):
    """Build the pulse and retain its exact zero bins for the FFT."""
    corners = real_coordinates(ormsby_corners, "ormsby_corners")
    if (
        corners.shape != (4,)
        or not np.isfinite(corners).all()
        or corners[0] <= 0
        or np.any(np.diff(corners) <= 0)
        or corners[-1] >= f[-1]
    ):
        raise ValueError(
            "Ormsby requires four increasing positive corners below Nyquist"
        )
    a, b, c, d = corners
    amplitude = np.minimum(
        np.clip((f - a) / (b - a), 0, 1), np.clip((d - f) / (d - c), 0, 1)
    )
    spectrum = amplitude * np.exp(2j * np.pi * f * center_time)
    spectrum[0] = spectrum[-1] = 0.0
    raw = np.fft.irfft(np.conj(spectrum), n=n) / sample_interval
    parameters["ormsby_corners_hz"] = corners.tolist()
    return raw, amplitude


def _burst_window(t, duration, center_time, record_duration):
    """Return local pulse time and a Hann window for a burst or chirp."""
    if (
        not np.isfinite(duration)
        or duration <= 0
        or center_time - duration / 2 < 0
        or center_time + duration / 2 >= record_duration
    ):
        raise ValueError("The full burst/chirp interval must lie inside the record")
    u = t - (center_time - duration / 2)
    inside = (u >= 0) & (u <= duration)
    window = np.zeros(len(t))
    window[inside] = np.sin(np.pi * u[inside] / duration) ** 2
    return u, window


@dataclass(frozen=True)
class _SamplingGrid:
    """Time samples in seconds and corresponding nonnegative FFT bins in Hz."""

    time: np.ndarray
    frequency: np.ndarray
    record_duration: float
    sample_interval: float


def _sample_waveform(
    kind,
    grid,
    center_time,
    frequency,
    duration,
    chirp_start,
    chirp_end,
    ormsby_corners,
    custom,
):
    """Sample the requested pulse before peak normalization or band limiting."""
    t, f = grid.time, grid.frequency
    record_duration, sample_interval = grid.record_duration, grid.sample_interval
    n = len(t)
    tau = t - center_time
    parameters = {"center_time_s": float(center_time)}
    amplitude = None
    if kind in ("ricker", "sine_burst", "sinusoid", "gaussian_derivative"):
        frequency = positive_scalar(frequency, "frequency")
        if frequency >= f[-1]:
            raise ValueError("Source frequency must be positive and below Nyquist")
        parameters["frequency_hz"] = float(frequency)
    if kind in ("sine_burst", "chirp"):
        duration = positive_scalar(duration, "duration")
        u, window = _burst_window(t, duration, center_time, record_duration)
        parameters["duration_s"] = float(duration)
    if kind == "ricker":
        # Carcione et al. (2021), Eq. 24 (METHODS.md). q is their a.
        # SRipple exposes the time shift and scales the sampled pulse below.
        q = np.pi * frequency * tau
        raw = (1 - 2 * q * q) * np.exp(-q * q)
    elif kind == "gaussian_derivative":
        q = 2 * np.pi * frequency * tau
        raw = -q * np.exp(-0.5 * q * q)
    elif kind == "sinusoid":
        if not np.isclose(
            frequency * record_duration,
            round(frequency * record_duration),
            rtol=1e-10,
            atol=1e-10,
        ):
            raise ValueError(
                "A periodic sinusoid must have an integer number of cycles in the record; otherwise choose sine_burst"
            )
        raw = np.sin(2 * np.pi * frequency * tau)
    elif kind == "sine_burst":
        raw = window * np.sin(2 * np.pi * frequency * tau)
    elif kind == "chirp":
        chirp_start = positive_scalar(chirp_start, "chirp_start")
        chirp_end = positive_scalar(chirp_end, "chirp_end")
        if not chirp_start < chirp_end < f[-1]:
            raise ValueError(
                "Chirp frequencies must be positive, increasing and below Nyquist"
            )
        phase = (
            2
            * np.pi
            * (chirp_start * u + 0.5 * (chirp_end - chirp_start) * u * u / duration)
        )
        raw = window * np.sin(phase)
        parameters.update(
            chirp_start_hz=float(chirp_start), chirp_end_hz=float(chirp_end)
        )
    elif kind == "ormsby":
        raw, amplitude = _ormsby(
            f, ormsby_corners, center_time, n, sample_interval, parameters
        )
    else:
        if not callable(custom):
            raise ValueError("custom source requires custom(time_s)")
        try:
            raw = real_coordinates(custom(t.copy()), "custom source")
        except Exception as error:
            raise ValueError("custom(time_s) failed: " + str(error)) from error
        parameters["custom_function"] = getattr(custom, "__name__", "callable")
    return raw, amplitude, parameters


def _force_spectrum(
    raw, t, f, kind, peak_force, sample_interval, frequency, record_duration, amplitude
):
    """Normalize the requested waveform and enforce analytical spectral zeros."""
    # Widen before abs, division or multiplication. In particular,
    # abs(int16(-32768)) wraps in int16, and float16 saturates at 65504.
    raw = real_coordinates(raw, "source waveform")
    if raw.shape != t.shape or not np.isfinite(raw).all():
        raise ValueError(
            "The source function must return one finite real value per time sample"
        )
    peak = float(np.max(abs(raw)))
    if peak <= 0:
        raise ValueError("The source waveform is identically zero")
    requested = np.array(raw / peak * peak_force, float, copy=True)
    spectrum = np.conj(np.fft.rfft(requested)) * sample_interval
    # Analytically absent bins can contain FFT roundoff. Only the two
    # sources with explicitly prescribed spectral support use this mask.
    if kind == "sinusoid":
        spectrum[np.arange(len(f)) != round(frequency * record_duration)] = 0.0
    elif kind == "ormsby":
        spectrum[amplitude == 0] = 0.0
    return requested, spectrum


def _filter_spectrum(
    spectrum,
    f,
    n,
    sample_interval,
    max_frequency,
    peak_force,
    taper_fraction,
    amplitude_floor,
):
    """Apply the user band and return the force, active bins and diagnostics."""
    original = spectrum.copy()
    spectrum[0] = 0.0
    spectrum[-1] = 0.0
    # Compare the original positive-frequency spectrum on both sides
    # of the cutoff before applying optional tapering or amplitude pruning.
    beyond = np.arange(len(f)) > _last_bin(max_frequency, n, sample_interval)
    positive_peak = float(np.max(abs(original[1:])))
    omitted = float(np.max(abs(original[beyond]), initial=0.0))
    omitted_fraction = omitted / positive_peak if positive_peak else 0.0
    band = np.ones(len(f))
    band[beyond] = 0.0
    if taper_fraction > 0:
        start = max_frequency * (1 - taper_fraction)
        roll = (f > start) & ~beyond
        band[roll] = 0.5 * (
            1 + np.cos(np.pi * (f[roll] - start) / (max_frequency - start))
        )
    spectrum *= band
    maximum = float(np.max(abs(spectrum)))
    spectrum[abs(spectrum) < amplitude_floor * maximum] = 0.0
    weights = np.full(len(f), 2.0)
    weights[[0, -1]] = 1.0
    original_energy = float(np.sum(weights * abs(original) ** 2))
    kept_energy = float(np.sum(weights * abs(spectrum) ** 2))
    if (
        not np.isfinite(original_energy)
        or original_energy <= 0
        or kept_energy / original_energy < 0.01
    ):
        raise ValueError(
            "Less than 1% of the source energy remains in the simulation band; increase max_frequency or change the source"
        )
    used = np.fft.irfft(np.conj(spectrum), n=n) / sample_interval
    filtered_peak = float(np.max(abs(used)))
    if filtered_peak <= 0 or not np.isfinite(filtered_peak):
        raise ValueError("No usable source remains after bandlimiting")
    gain = peak_force / filtered_peak
    spectrum *= gain
    used *= gain
    active = (f > 0) & (abs(spectrum) > 0)
    return used, active, omitted_fraction, kept_energy / original_energy, gain


def prepare_source(
    kind="ricker",
    *,
    record_duration=2.0,
    sample_interval=0.005,
    max_frequency=24.0,
    peak_force=1.0,
    center_time=0.25,
    frequency=8.0,
    duration=0.4,
    chirp_start=3.0,
    chirp_end=12.0,
    ormsby_corners=(2.0, 4.0, 10.0, 14.0),
    taper_fraction=0.0,
    amplitude_floor=0.0,
    custom=None,
    custom_periodic=False,
):
    """Prepare a force waveform and its exact transform-consistent spectrum.

    Parameters
    ----------
    kind : {'ricker', 'sine_burst', 'sinusoid', 'gaussian_derivative', 'chirp', 'ormsby', 'custom'}, optional
        Default: 'ricker'.
        Source shape. Sinusoid is periodic steady state; burst/chirp use finite
        Hann envelopes. Custom is a user-supplied callable.
    record_duration : float, optional
        Default: 2.0.
        Positive record period T in seconds. Frequency spacing is df=1/T; all
        synthesized records repeat with period T.
    sample_interval : float, optional
        Default: 0.005.
        Positive time step dt in seconds. T/dt must be an even integer >=8;
        Nyquist is 1/(2*dt).
    max_frequency : float, optional
        Default: 24.0.
        Positive highest simulated frequency, Hz, strictly below Nyquist. Higher
        bins, DC and Nyquist are removed.
    peak_force : float, optional
        Default: 1.0.
        Positive peak force in N after DC removal/bandlimiting and
        renormalization.
    center_time : float, optional
        Default: 0.25.
        Waveform centre/delay in seconds within [0,T). Burst/chirp must fit
        completely around it. No additional delay is needed during synthesis.
    frequency : float, optional
        Default: 8.0.
        Positive frequency, Hz: spectral peak for Ricker/derivative Gaussian,
        carrier for burst/sinusoid. Sinusoid must fit an integer number of
        cycles in T.
    duration : float, optional
        Default: 0.4.
        Positive burst/chirp envelope length in seconds; applies only to these
        shapes.
    chirp_start : float, optional
        Default: 3.0.
        Positive start frequency in Hz for the linear chirp.
    chirp_end : float, optional
        Default: 12.0.
        Chirp end frequency in Hz, greater than chirp_start and below Nyquist.
    ormsby_corners : sequence of four float, optional
        Default: (2.0, 4.0, 10.0, 14.0).
        Increasing positive Hz values (f1,f2,f3,f4) below Nyquist: ramp up, flat
        passband, ramp down. Used only by Ormsby.
    taper_fraction : float, optional
        Default: 0.0.
        Fraction in [0,1) of the top simulation band with a cosine roll-off; .1
        means the final 10%. Zero disables this taper.
    amplitude_floor : float, optional
        Default: 0.0. Retain all nonzero in-band frequencies.
        Fraction in [0,1) of maximum spectral amplitude below which bins are
        omitted. This reduces mechanical solves but changes the used force;
        inspect previews.
    custom : callable or None, optional
        Default: None.
        For kind=custom: custom(time_s) receives a 1D seconds array and must
        return a same-shaped, finite, real dimensionless waveform. Peak force is
        assigned after filtering.
    custom_periodic : bool, optional
        Default: False.
        Only for custom: True declares a periodic source; False treats it as a
        pulse for record-window notes. It does not change Fourier periodicity.

    Returns
    -------
    SampledSource
        Requested and used force (N), time (s), positive-frequency spectrum (N s), active mask and sampling/filter metadata.

    Notes
    -----
    Prepare a real force waveform and the exact spectrum used in synthesis.

    Built-ins and custom(time_s) are normalized to peak_force N after mean
    removal and bandlimiting. custom returns a real dimensionless shape.
    T/dt must be an even integer; max_frequency must lie below Nyquist.
    Pure sinusoid frequency must fit an integer number of cycles in T.
    A sine burst and chirp have Hann envelopes of length duration, centered
    at center_time. Ricker/derivative-Gaussian use frequency as their spectral
    peak. Ormsby uses a four-corner trapezoidal amplitude spectrum.
    """
    kind = _source_kind(kind, custom_periodic)
    record_duration = positive_scalar(record_duration, "record_duration")
    sample_interval = positive_scalar(sample_interval, "sample_interval")
    max_frequency = positive_scalar(max_frequency, "max_frequency")
    peak_force = positive_scalar(peak_force, "peak_force")
    center_time = finite_scalar(center_time, "center_time")
    taper_fraction = finite_scalar(taper_fraction, "taper_fraction")
    amplitude_floor = finite_scalar(amplitude_floor, "amplitude_floor")
    n = _sample_count(
        record_duration,
        sample_interval,
        max_frequency,
        center_time,
        taper_fraction,
        amplitude_floor,
    )
    t = np.arange(n) * sample_interval
    f = np.fft.rfftfreq(n, sample_interval)
    periodic = kind == "sinusoid" or (kind == "custom" and bool(custom_periodic))
    grid = _SamplingGrid(t, f, record_duration, sample_interval)
    raw, amplitude, parameters = _sample_waveform(
        kind,
        grid,
        center_time,
        frequency,
        duration,
        chirp_start,
        chirp_end,
        ormsby_corners,
        custom,
    )
    requested, spectrum = _force_spectrum(
        raw,
        t,
        f,
        kind,
        peak_force,
        sample_interval,
        frequency,
        record_duration,
        amplitude,
    )
    used, active, omitted_fraction, energy_fraction, gain = _filter_spectrum(
        spectrum,
        f,
        n,
        sample_interval,
        max_frequency,
        peak_force,
        taper_fraction,
        amplitude_floor,
    )
    energy = used * used
    cumulative = np.cumsum(energy) / energy.sum()
    start_index = int(np.searchsorted(cumulative, 0.0005))
    end_index = min(n - 1, int(np.searchsorted(cumulative, 0.9995)))
    edge = max(1, int(np.ceil(0.02 * n)))
    bandwidth_warning = None
    if omitted_fraction >= 0.01:
        bandwidth_warning = (
            f"Insufficient frequency range. Above {max_frequency:g} Hz the requested "
            f"source still reaches {omitted_fraction:.2%} of its peak spectral amplitude. "
            "Increase max_frequency (MAX_FREQUENCY_HZ in the notebook) to reduce "
            "pulse distortion. Reduce the sample interval if Nyquist limits the range."
        )
        warnings.warn(bandwidth_warning, UserWarning, stacklevel=2)
    metadata = {
        "omitted_peak_fraction": omitted_fraction,
        "bandwidth_warning": bandwidth_warning,
        "record_duration_s": float(record_duration),
        "sample_interval_s": float(sample_interval),
        "frequency_step_hz": 1 / float(record_duration),
        "nyquist_hz": float(f[-1]),
        "max_simulation_frequency_hz": float(max_frequency),
        "peak_force_N": float(peak_force),
        "source_kind": kind,
        "parameters": parameters,
        "periodic_source": periodic,
        "taper_fraction": float(taper_fraction),
        "amplitude_floor": float(amplitude_floor),
        "DC_removed": True,
        "requested_mean_force_N": float(np.mean(requested)),
        "band_energy_fraction_before_peak_renormalization": energy_fraction,
        "postfilter_peak_gain": float(gain),
        "active_frequency_count": int(active.sum()),
        "energy_start_s": float(t[start_index]),
        "energy_end_s": float(t[end_index]),
        "edge_peak_fraction": float(
            max(np.max(abs(used[:edge])), np.max(abs(used[-edge:]))) / peak_force
        ),
        "transform_convention": "S(f)=integral F(t) exp(+2 pi i f t) dt; inverse uses exp(-2 pi i f t)",
    }
    return SampledSource(kind, t, requested, used, f, spectrum, active, metadata)


def synthesize_source_records(
    transfer, frequencies, source, *, derivative_order=0, profile=None
):
    """Apply the actual source spectrum and produce real time records.

    Parameters
    ----------
    transfer : complex ndarray, shape (nf, nr)
        Mechanical response per unit force at the active frequencies. Use a
        displacement response for velocity/acceleration derivatives.
    frequencies : array_like, shape (nf,)
        Positive finite frequencies f in Hz. Omega=2*pi*f is angular frequency
        in rad/s. Supply exactly source.active_frequencies, in that order.
    source : SampledSource
        Source returned by prepare_source; includes its timing and postfilter
        force amplitude.
    profile : SeabedProfile, optional
        Original profile for the noncausal damping warning. Arrays alone carry no material law.
    derivative_order : {0, 1, 2}, optional
        Default: 0.
        Time-derivative order: multiply spectra by (-i*omega)**order in the
        exp(-i*omega*t) convention. 0 leaves the response unchanged, 1 gives
        velocity/strain rate, 2 acceleration.

    Returns
    -------
    tuple
        time_s (nt,), traces (nt,nr), and active-frequency spectra (nf,nr). Displacement traces are m, velocity m/s, acceleration m/s^2; strain/rate and pressure retain corresponding physical units.

    Notes
    -----
    Apply the actual force spectrum and form real records with physical scaling.

    transfer has shape (active frequency, receiver); frequencies must match
    source.active_frequencies. derivative_order 1/2 converts displacement
    to velocity/acceleration (or strain to strain rate for order 1).
    Frequencies not used by the source remain exactly zero. No extra delay
    is applied: the previewed force already contains its timing/phase.
    """
    if not isinstance(source, SampledSource):
        raise TypeError("source must be a SampledSource")
    f = real_coordinates(frequencies, "frequencies")
    H = np.asarray(transfer, complex)
    if f.shape != source.active_frequencies.shape or not np.allclose(
        f, source.active_frequencies, rtol=1e-12, atol=1e-12
    ):
        raise ValueError(
            "Transfer frequencies must match the active source frequencies"
        )
    if H.ndim != 2 or H.shape[0] != len(f) or not np.isfinite(H).all():
        raise ValueError("transfer must be a finite (frequency, receiver) array")
    derivative_order = integer_limit(derivative_order, "derivative_order", 0)
    if derivative_order > 2:
        raise ValueError("derivative_order must be 0, 1 or 2")
    from ._waveform_checks import warn_time_law

    warn_time_law(profile)
    # SRipple uses exp(-i*w*t). Each derivative contributes -i*w. Conjugate
    # for NumPy's positive-sign inverse and undo the source transform's dt.
    response = (
        H
        * source.spectrum[source.active, None]
        * (-2j * np.pi * f[:, None]) ** derivative_order
    )
    full = np.zeros((len(source.frequency), H.shape[1]), complex)
    full[source.active] = response
    traces = np.fft.irfft(np.conj(full), n=len(source.time), axis=0) / source.dt
    return source.time.copy(), traces, response
