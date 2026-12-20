# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared validation for frequency responses and time traces."""

import warnings
from numbers import Real

import numpy as np


def synthesis_damping(profile, damping):
    if damping is None:
        missing = [f"layer {i}" for i,m in enumerate(profile.layers,1) if m.ds is None]
        if profile.halfspace.ds is None:
            missing.append("half-space")
        if missing:
            raise ValueError(
                "Missing dp/ds in " + ", ".join(missing) + ". Synthetic records require "
                "positive damping in every solid. Set the material ratios or pass a "
                "positive damping value for the unspecified solids (damping=0.02 "
                "sets 2% for materials without ratios)."
            )
        return 0.0
    if (
        isinstance(damping, (bool, np.bool_))
        or not isinstance(damping, Real)
        or not np.isfinite(damping)
        or not 0 <= damping < .5
    ):
        raise ValueError("Specify finite damping > 0 and below 0.5 for solids without dp/ds. Use zero only with explicit positive material ratios.")
    return float(damping)


def receiver_floor(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or not 0 < value <= 1
    ):
        raise ValueError("receiver_floor must be a fraction in (0, 1], for example 1e-6")
    return float(value)


def warn_time_law(profile):
    # The profile must be the original material law, before frequency resolution.
    if profile is not None and not profile.frequency_dependent:
        warnings.warn(
            "Hysteretic damping is noncausal and can produce motion "
            "before the first arrival. For arrival-time studies consider Kjartansson or Kelvin-Voigt "
            "damping with a reference frequency and check source bandwidth and timing.",
            UserWarning,
            stacklevel=3,
        )
