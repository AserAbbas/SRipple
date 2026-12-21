# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared validation for frequency responses and time traces."""

import warnings
from numbers import Real

import numpy as np


def finite_scalar(value, name):
    """Validate before conversion so a switch cannot become a physical input."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be one finite real number, without booleans or units.")
    return float(value)


def positive_scalar(value, name):
    value = finite_scalar(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive and finite.")
    return value


def integer_limit(value, name, minimum):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def convergence_scope(observables, observed):
    # A user-defined quantity can be a difference, a ratio or only a subset
    # of the receiver line. Its convergence need not bound the raw response.
    return {
        "convergence_scope": "components" if observables is None else "callback_outputs_only",
        "checked_observables": list(observed),
    }


def check_rtol(value):
    """Boolean switches are not relative tolerances."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError("rtol must be positive and finite")


def real_coordinates(values, name):
    """Reject invalid physical coordinates before NumPy can coerce them."""
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf" or (
        not isinstance(values, np.ndarray)
        and any(isinstance(v, (bool, np.bool_)) for v in np.asarray(values, object).flat)
    ):
        raise ValueError(f"{name} must contain real numbers, without booleans or complex values.")
    return raw.astype(float, copy=False)


def range_verified(history, rtol):
    """Confirm a small real-axis tail change on the next extension too.

    A single oscillatory increment can integrate to nearly zero by chance,
    even when the remaining tail is significant. Each entry contains the
    worst change across all receivers and requested observables.
    """
    return len(history) >= 2 and all(check["relative_change"] < rtol for check in history[-2:])


def synthesis_damping(profile, damping):
    if damping is None:
        missing = [f"layer {i}" for i, m in enumerate(profile.layers, 1) if m.ds is None]
        if profile.halfspace.ds is None:
            missing.append("half-space")
        if missing:
            raise ValueError(
                "Missing dp/ds in " + ", ".join(missing) + ". Synthetic records require "
                "an explicit damping choice. Set dp and ds or pass damping=0 "
                "for zero loss or damping=0.02 for 2% in solids without ratios."
            )
        return 0.0
    if (
        isinstance(damping, (bool, np.bool_))
        or not isinstance(damping, Real)
        or not np.isfinite(damping)
        or not 0 <= damping < 0.5
    ):
        raise ValueError("Specify finite damping in [0, 0.5) for solids without dp/ds.")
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
    if profile is not None and not profile.frequency_dependent and profile.max_damping(1.0) > 0:
        warnings.warn(
            "Hysteretic damping is noncausal and can produce motion "
            "before the first arrival. For arrival-time studies consider Kjartansson or Kelvin-Voigt "
            "damping with a reference frequency and check source bandwidth and timing.",
            UserWarning,
            stacklevel=3,
        )
