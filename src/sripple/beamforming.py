# SPDX-License-Identifier: GPL-3.0-or-later
"""Frequency-domain beamforming of linear-array spectra."""

from __future__ import annotations

import numpy as np

from ._waveform_checks import integer_limit, real_coordinates

__all__ = ["fdbf_power", "pick_maximum"]


def _check_image_options(steering, weighting, normalize_traces):
    for name, value, choices in (
        ("IMAGE_STEERING", steering, ("cylindrical", "plane")),
        ("IMAGE_WEIGHTING", weighting, ("none", "sqrt")),
    ):
        if not isinstance(value, str) or value not in choices:
            raise ValueError(
                f"{name} must be {choices[0]!r} or {choices[1]!r}. Received {value!r}."
            )
    if not isinstance(normalize_traces, (bool, np.bool_)):
        raise ValueError("IMAGE_NORMALIZE_TRACES must be True or False.")


def _steering_matrix(phase, steering):
    if steering == "plane":
        return np.exp(-1j * phase)
    # Zywicki & Rix (2005), doi:10.1061/(ASCE)1090-0241(2005)131:8(970).
    # With exp(-i omega t), outgoing displacement has the phase of H0^(1).
    # Its unit conjugate cancels phase without imposing a geometric weight.
    from scipy.special import j0, y0

    h = j0(phase) + 1j * y0(phase)
    return h.conj() / np.abs(h)


def fdbf_power(
    spectra: np.ndarray,
    offsets: np.ndarray,
    frequencies: np.ndarray,
    velocities: np.ndarray,
    normalize_traces: bool = True,
    min_receivers: int = 3,
    *,
    steering: str = "plane",
    weighting: str = "none",
) -> np.ndarray:
    """Array power with one row per frequency and one column per trial speed.

    The Python function preserves the historical plane-wave default. Step 6
    of Synthetic Simulation selects cylindrical steering explicitly. Use
    positive horizontal distances in metres for cylindrical steering or
    square-root weighting. Supply spectra with shape (n_frequency, n_offset)
    under the exp(-i omega t) time convention and speeds in m/s.

    With normalize_traces=True, divide each usable complex spectrum by its
    magnitude before applying receiver weights. Weighting 'none' uses one
    per trace. 'sqrt' multiplies each trace by sqrt(distance in metres).
    The result is the squared magnitude of the sum, without row scaling.
    Missing and zero samples have zero contribution. Insufficient distinct
    usable distances give a NaN row. Picks are apparent velocities.
    """
    _check_image_options(steering, weighting, normalize_traces)
    min_receivers = integer_limit(min_receivers, "min_receivers", 2)
    r = real_coordinates(offsets, "offsets")
    f = real_coordinates(frequencies, "frequencies")
    v = real_coordinates(velocities, "velocities")
    for name, axis in (("offsets", r), ("frequencies", f), ("velocities", v)):
        if axis.ndim != 1 or not np.isfinite(axis).all():
            raise ValueError(
                f"{name} must be a one-dimensional array of finite numbers."
            )
    if np.any(v <= 0):
        raise ValueError("Trial velocities must be positive in m/s.")
    if (steering == "cylindrical" or weighting == "sqrt") and np.any(r <= 0):
        raise ValueError(
            "Cylindrical steering and sqrt weighting require positive source distances in m."
        )
    if steering == "cylindrical" and np.any(f <= 0):
        raise ValueError(
            "Cylindrical steering needs positive frequencies in Hz. Exclude the DC bin."
        )
    u = np.array(spectra, dtype=complex)
    if u.shape != (f.size, r.size):
        raise ValueError(
            f"spectra needs shape ({f.size}, {r.size}) for frequencies and offsets."
        )
    mag = np.abs(u)
    valid = np.isfinite(u) & np.isfinite(mag) & (mag > 0)
    u[~valid] = 0
    if normalize_traces:
        np.divide(u, mag, out=u, where=valid)
    if weighting == "sqrt":
        # Per-receiver amplitude weight. Pair weights are sqrt(r_i*r_j).
        u *= np.sqrt(r)
    power = np.full((f.size, v.size), np.nan)
    for i, fi in enumerate(f):
        if np.unique(r[valid[i]]).size < min_receivers:
            continue
        # Plane-wave sum: Zywicki & Rix (2005), Eqs. 12-13, rank-one form.
        phase = np.outer(2 * np.pi * fi / v, r)
        power[i] = np.abs(_steering_matrix(phase, steering) @ u[i]) ** 2
    return power


def pick_maximum(power: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    """Phase velocity of the maximum power at each frequency; NaN where the
    power row has no finite positive value (no usable signal) or is constant
    over velocity (no velocity information). A tie between distinct
    velocities also gives NaN, since the data do not identify one peak.
    """
    P = real_coordinates(power, "power")
    v = real_coordinates(velocities, "velocities")
    if P.ndim != 2 or v.ndim != 1 or P.shape[1] != len(v):
        raise ValueError("Supply one trial velocity per column of a 2D power array.")
    if not np.isfinite(v).all() or np.any(v <= 0):
        raise ValueError("Trial velocities must be finite and positive in m/s.")
    out = np.full(P.shape[0], np.nan)
    for i, p in enumerate(P):
        fin = np.isfinite(p)
        if not fin.any():
            continue  # no usable signal
        q = p[fin]
        top = q.max()
        if (
            not top > 0 or np.ptp(q) <= 1e-12 * top
        ):  # no power, or constant over all finite bins (zeros included)
            continue
        # An aliased wave can yield identical separated maxima. A first-
        # index tie break would reverse the pick when the grid is reversed.
        tied = v[fin][top - q <= 1e-12 * top]
        if np.all(tied == tied[0]):
            out[i] = tied[0]
    return out
