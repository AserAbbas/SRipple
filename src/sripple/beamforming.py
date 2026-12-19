# SPDX-License-Identifier: GPL-3.0-or-later
"""Frequency-domain beamforming of linear-array spectra."""
from __future__ import annotations

import numpy as np

__all__ = ["fdbf_power", "pick_maximum"]


def fdbf_power(spectra: np.ndarray, offsets: np.ndarray, frequencies: np.ndarray,
               velocities: np.ndarray, normalize_traces: bool = True,
               min_receivers: int = 3) -> np.ndarray:
    """Plane-wave steered power P(f, v) for spectra of shape (n_freq, n_offsets).

    Zero or non-finite traces are excluded (and, with ``normalize_traces``,
    never divided by zero). A frequency is returned as a row of NaN, so that
    ``pick_maximum`` reports it as missing, unless at least ``min_receivers``
    usable traces remain at distinct offsets with nonzero aperture: with fewer,
    there is no (or no unambiguous) inter-receiver phase gradient from which
    to estimate a phase velocity.
    """
    U = np.array(spectra, dtype=complex)
    mag = np.abs(U)
    valid = np.isfinite(U) & (mag > 0)
    if normalize_traces:
        U = np.where(valid, U / np.where(valid, mag, 1.0), 0.0)
    else:
        U = np.where(valid, U, 0.0)
    r = np.asarray(offsets, float)
    P = np.full((len(frequencies), len(velocities)), np.nan)
    for i, fi in enumerate(frequencies):
        rv = np.unique(r[valid[i]])
        if rv.size < max(int(min_receivers), 2) or np.ptp(rv) <= 0:
            continue
        # Zywicki & Rix (2005), Eqs. 12-13 (METHODS.md), plane-wave case.
        # A single spectrum vector gives rank-one power. Steering cancels
        # exp(+i*k*r) under SRipple's sign convention, with k = 2*pi*f/v.
        steer = np.exp(-1j * np.outer(2 * np.pi * fi / np.asarray(velocities), r))
        P[i] = np.abs(steer @ U[i]) ** 2
    return P


def pick_maximum(power: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    """Phase velocity of the maximum power at each frequency; NaN where the
    power row has no finite positive value (no usable signal) or is constant
    over velocity (no velocity information)."""
    P = np.asarray(power, float)
    v = np.asarray(velocities, float)
    out = np.full(P.shape[0], np.nan)
    for i, p in enumerate(P):
        fin = np.isfinite(p)
        if not fin.any():
            continue                                   # no usable signal
        q = p[fin]
        top = q.max()
        if not top > 0 or np.ptp(q) <= 1e-12 * top:   # no power, or constant over all finite bins (zeros included)
            continue
        out[i] = v[fin][np.argmax(q)]
    return out
