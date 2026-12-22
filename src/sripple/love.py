# SPDX-License-Identifier: GPL-3.0-or-later
"""SH/Love waves in isotropic layered solids, with the package loss convention.

Elastic phase brackets are independently checked, then stable SH interface
matching follows all branches collectively in signed half-space wavenumber.
Decaying passive roots are accepted; resolved non-decaying continuations are
explicit diagnostic exclusions, and unresolved branches fail strict checks.
Inviscid water exerts no SH traction and does not alter Love dispersion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import brentq

from . import _love_matching as matching
from .control import checkpoint, controlled
from .profile import _boolean, _damping_ratio, _integer_count, _positive_scalar, complex_moduli


@dataclass(frozen=True)
class LoveOptions:
    """Numerical checks and finite work limits for SH/Love modes.

    Parameters
    ----------
    residual_tolerance : float, default 1e-8
        Maximum smallest/largest singular-value ratio of the interface system.
    velocity_rtol : float, default 1e-7
        Maximum dimensionless discrepancy between two loss-continuation paths.
    phase_step : float, default pi/8
        Maximum phase subdivision (radians) in the independent elastic count check.
    max_phase_steps : int, default 20000
        Work cap for phase subdivisions, shape sampling and residue quadrature.
    max_modes : int or None, default None
        Explicit positive mode cap, or None to use the counted modes automatically.
    max_continuation_steps : int, default 8192
        Limit on accepted/retried damping-continuation steps per frequency/path.
    max_boundary_unknowns : int, default 1025
        Maximum interface-matching matrix dimension (2*n_layers+1).
    max_root_evaluations : int, default 200
        Iteration budget for root correction; the fallback uses this evaluation cap.
    continuation_step : float, default .125
        Largest step in dimensionless loss fraction from elastic (0) to full loss (1).
    minimum_continuation_step : float, default 1/8192
        Smallest retry step before association is declared unresolved.
    derivative_rtol : float, default 5e-4
        Retained option name: now the relative agreement tolerance between analytic
        modal-energy integrals and an independent Gauss check of the coefficient.
    frequency_rescue_steps : tuple of float, default (0.002, 0.005, 0.01)
        Relative frequency offsets d tried, in order, when a frequency keeps
        unresolved Love slots after the loss continuation. For each d the fully
        resolved neighbours f(1-2d), f(1-d) and f(1+d), f(1+2d) predict the roots
        at f, which are corrected with the same interface tolerance. A root is
        recovered only if both directions give the same root set and every
        correction stays inside its disjoint root neighbourhood. An empty tuple
        disables recovery. Each value must satisfy 0 < d <= 0.05.

    Notes
    -----
    All checks are mandatory for accepted Love modes. Scalar damping is supplied
    to compute_love_modes; it is not a LoveOptions field.
    """

    residual_tolerance: float = 1e-8
    velocity_rtol: float = 1e-7
    phase_step: float = np.pi / 8
    max_phase_steps: int = 20000
    max_modes: Optional[int] = (
        None  # None: use the counted modes; explicit integers remain resource caps.
    )
    max_continuation_steps: int = 8192
    max_boundary_unknowns: int = 1025
    max_root_evaluations: int = 200
    continuation_step: float = 0.125
    minimum_continuation_step: float = 1 / 8192
    derivative_rtol: float = 5e-4
    frequency_rescue_steps: tuple = (0.002, 0.005, 0.01)

    def __post_init__(self):
        for key in (
            "residual_tolerance",
            "velocity_rtol",
            "phase_step",
            "continuation_step",
            "minimum_continuation_step",
            "derivative_rtol",
        ):
            object.__setattr__(self, key, _positive_scalar(getattr(self, key), key))
        if (
            self.phase_step > np.pi / 4
            or self.continuation_step > 1
            or self.minimum_continuation_step > self.continuation_step
        ):
            raise ValueError("Invalid phase or continuation step")
        for key in (
            "max_phase_steps",
            "max_modes",
            "max_root_evaluations",
            "max_continuation_steps",
            "max_boundary_unknowns",
        ):
            value = getattr(self, key)
            if key == "max_modes" and value is None:
                continue
            object.__setattr__(self, key, _integer_count(value, key))
        steps = self.frequency_rescue_steps
        if isinstance(steps, (str, bytes)) or not hasattr(steps, "__iter__"):
            raise ValueError("frequency_rescue_steps must be a sequence of relative offsets")
        steps = tuple(_positive_scalar(value, "frequency_rescue_steps") for value in steps)
        if any(value > 0.05 for value in steps):
            raise ValueError("frequency_rescue_steps values must satisfy 0 < d <= 0.05")
        object.__setattr__(self, "frequency_rescue_steps", steps)


class LoveError(RuntimeError):
    def __init__(self, message, result=None):
        super().__init__(message)
        self.result = result


def _material(material, damping, fraction):
    mu0 = material.density * material.vs**2
    mu = complex_moduli(material, damping)[1]
    return mu0 + fraction * (mu - mu0)


def _q(k, w, mu, rho):
    # Positive real part gives decay for exp(-q z), with outgoing limit -i|q|.
    q = np.sqrt(np.asarray(k, dtype=complex) ** 2 - rho * w * w / mu + 0j)
    incoming = (abs(q.real) <= 1e-12 * abs(q)) & (q.imag > 0)
    return np.where(incoming, -q, q)


def _transfer(u, t, q, mu, h, scale):
    """Upward SH state, traction scaled by scale; bounded exponential factors."""
    # Haskell (1953), Sec. 9 (METHODS.md). Propagate the continuous SH
    # displacement and shear traction upward by h. SRipple removes the common
    # exponential growth at each step and records the log scale separately.
    x = q * h
    shift = np.abs(x.real)
    plus = np.exp(x - shift)
    minus = np.exp(-x - shift)
    C = (plus + minus) / 2
    S = np.empty_like(q)
    small = abs(x) < 1e-5
    S[small] = h * (1 + x[small] ** 2 / 6 + x[small] ** 4 / 120) * np.exp(-shift[small])
    np.divide(plus - minus, 2 * q, out=S, where=~small)
    a = C * u - S * (scale / mu) * t
    b = -(mu / scale) * q * q * S * u + C * t
    norm = np.maximum(abs(a), abs(b))
    if np.any(~np.isfinite(norm)) or np.any(norm == 0):
        raise LoveError("Degenerate SH layer state")
    return a / norm, b / norm, shift + np.log(norm)


def _surface_state(profile, k, w, damping=0.0, fraction=1.0):
    profile = profile.at_frequency(w / (2 * np.pi), damping)
    k = np.atleast_1d(np.asarray(k, complex))
    hs = profile.halfspace
    scale = hs.density * hs.vs * w
    mu = _material(hs, damping, fraction)
    q = _q(k, w, mu, hs.density)
    u = np.ones(k.shape, complex)
    t = -mu * q / scale
    logs = np.zeros(k.shape)
    for layer in reversed(profile.layers):
        mu = _material(layer, damping, fraction)
        q = _q(k, w, mu, layer.density)
        u, t, increment = _transfer(u, t, q, mu, layer.thickness, scale)
        logs += increment
    return u, t, scale, logs


def sh_surface_green(profile, wavenumbers, omega, *, damping=0.0):
    """Evaluate the SH displacement response to Fourier-domain surface traction.

    Parameters
    ----------
    profile : SeabedProfile
        Isotropic layered solids, with optional inviscid water; depth z is
        positive downward from the seabed/free surface.
    wavenumbers : array_like
        Finite horizontal wavenumbers k in rad/m (real or complex).
    omega : float
        Positive angular frequency in rad/s, equal to 2*pi*f_Hz.
    damping : float, optional
        Default: 0.0.
        Nonnegative dimensionless fallback D for materials without explicit
        dp/ds. Per-material P/S ratios override it. Modal solvers default to 0;
        synthesis requires explicit ratios or a scalar for unspecified solids.
        Use zero for elastic material.

    Returns
    -------
    complex ndarray
        Displacement/traction in m/Pa for each wavenumber. This alone is not a 3D point-force response.

    Notes
    -----
    SH displacement per transverse Fourier traction, m/Pa in k space.

    Physical surface traction is -1 in the downward-z convention, as in the
    existing P-SV Green functions. Water is ignored only by this SH component.
    This function alone is not a 3-D point-force Green response.
    """
    omega = _positive_scalar(omega, "omega")
    damping = _damping_ratio(damping)
    if not isinstance(wavenumbers, np.ndarray) and any(
        isinstance(x, (bool, np.bool_)) for x in np.asarray(wavenumbers, dtype=object).flat
    ):
        raise ValueError("wavenumbers must be finite real or complex numbers, without booleans")
    k = np.asarray(wavenumbers)
    if not k.size or k.dtype.kind not in "iufc" or not np.isfinite(k).all():
        raise ValueError("wavenumbers must be finite real or complex numbers")
    u, t, scale, _ = _surface_state(profile, k, omega, damping)
    return -u / (scale * t)


def _reflected_sh_green(profile, k, w, damping):
    """Difference from the top homogeneous SH half-space, without tail cancellation."""
    k = np.atleast_1d(np.asarray(k, complex))
    profile = profile.at_frequency(w / (2 * np.pi), damping)
    if not profile.layers:
        return np.zeros(k.shape, complex)
    hs = profile.halfspace
    mu = _material(hs, damping, 1.0)
    Z = -mu * _q(k, w, mu, hs.density)
    for layer in reversed(profile.layers):
        mu = _material(layer, damping, 1.0)
        q = _q(k, w, mu, layer.density)
        mq = mu * q
        reflected = (mq + Z) / (mq - Z) * np.exp(-2 * q * layer.thickness)
        Z = -mq * (1 - reflected) / (1 + reflected)
    return 2 * reflected / (mq * (1 - reflected))


def _elastic_phase(profile, k, w, options, step_factor=1.0):
    k = np.atleast_1d(np.asarray(k, float))
    hs = profile.halfspace
    scale = hs.density * hs.vs * w
    q = np.sqrt(np.maximum(k * k - (w / hs.vs) ** 2, 0.0))
    mu = hs.density * hs.vs**2
    u = np.ones(k.shape)
    t = -mu * q / scale
    phase = np.arctan2(t, u)
    steps = 0
    for layer in reversed(profile.layers):
        work = (w * layer.thickness / layer.vs) / (options.phase_step * step_factor)
        if not np.isfinite(work) or work > options.max_phase_steps:
            raise LoveError("Love phase-step work limit exceeded")
        n = max(1, int(np.ceil(work)))
        steps += n
        if steps > options.max_phase_steps:
            raise LoveError("Love phase-step work limit exceeded")
        mu = layer.density * layer.vs**2
        q = np.sqrt(k * k - (w / layer.vs) ** 2 + 0j)
        for j in range(n):
            if j % 32 == 0:
                checkpoint("love_phase_chunk", steps=steps)
            previous = np.arctan2(t, u)
            a, b, _ = _transfer(u, t, q, mu, layer.thickness / n, scale)
            u, t = a.real, b.real
            angle = np.arctan2(t, u)
            delta = angle - previous
            phase += np.arctan2(np.sin(delta), np.cos(delta))
    return phase


def _fast_phase(profile, k, w):
    """Exact layer phase advance: elliptical rotation plus its winding count."""
    k = np.atleast_1d(np.asarray(k, float))
    hs = profile.halfspace
    scale = hs.density * hs.vs * w
    mu = hs.density * hs.vs**2
    u = np.ones(k.shape)
    t = -mu * np.sqrt(np.maximum(k * k - (w / hs.vs) ** 2, 0.0)) / scale
    phase = np.arctan2(t, u)
    for layer in reversed(profile.layers):
        q2 = k * k - (w / layer.vs) ** 2
        mu = layer.density * layer.vs**2
        old = np.arctan2(t, u)
        prop = q2 < 0
        q = np.sqrt(q2 + 0j)
        a, b, _ = _transfer(u, t, q, mu, layer.thickness, scale)
        new_u, new_t = a.real, b.real
        angle = np.arctan2(new_t, new_u)
        increment = np.arctan2(np.sin(angle - old), np.cos(angle - old))
        next_phase = phase + increment
        if np.any(prop):
            alpha = np.sqrt(-q2[prop])
            elliptic = mu * alpha / scale
            psi = np.arctan2(t[prop] / elliptic, u[prop])
            start = phase[prop] + np.arctan2(np.sin(psi - old[prop]), np.cos(psi - old[prop]))
            end = start + alpha * layer.thickness
            next_phase[prop] = end + np.arctan2(
                np.sin(angle[prop] - end), np.cos(angle[prop] - end)
            )
        u, t, phase = new_u, new_t, next_phase
    return phase


def _phase_count(phase):
    """Count propagating branches strictly below the half-space cutoff."""
    # A phase exactly at n*pi gives zero vertical decay at the endpoint.
    # Treat rounding to either side of the same integer consistently for
    # both phase calculations. A genuinely distinct count must still fail.
    turns = phase / np.pi
    nearest = round(turns)
    on_cutoff = abs(turns - nearest) <= 64 * np.finfo(float).eps * max(1, abs(turns))
    if on_cutoff:
        return max(0, nearest), int(nearest >= 0)
    return max(0, int(np.floor(turns)) + 1), 0


def _elastic_roots(profile, w, options, step_factor=1.0):
    hs = profile.halfspace
    vmin = profile.vs_min
    if not profile.layers or vmin >= hs.vs:
        return np.empty(0), {"count": 0, "cutoff_modes": 0, "phase_evaluations": 0}
    lo = w / hs.vs
    hi = w / vmin
    cache = {}

    def phase(k):
        if float(k) not in cache:
            cache[float(k)] = float(_fast_phase(profile, [k], w)[0])
        return cache[float(k)]

    count, cutoff = _phase_count(phase(lo))
    if options.max_modes is not None and count > options.max_modes:
        raise LoveError(
            f"Found {count} possible Love modes; increase max_modes or use None for automatic counting"
        )
    # Check the phase budget and independent count before bracketing roots.
    reference = float(_elastic_phase(profile, [lo], w, options, 0.5)[0])
    if _phase_count(reference)[0] != count:
        raise LoveError("Love mode count changed under phase refinement")
    roots = []
    for rank in range(count):
        checkpoint("love_elastic_root", rank=rank, count=count)

        def target(k, rank=rank):
            return phase(k) - rank * np.pi

        if target(lo) < 0 or target(hi) > 0:
            raise LoveError("Love Sturm count failed to bracket a mode")
        k = brentq(target, lo, hi, xtol=max(1e-15, hi * 1e-14), rtol=1e-13)
        if k <= lo * (1 + 1e-13):
            cutoff += 1
            continue
        roots.append(k)
    roots = np.asarray(roots)
    # Independent subdivided phase calculation checks the count and narrow
    # root intervals. It is vectorized over all modes, not rerun in every
    # scalar root iteration. Surface phase itself is ill-conditioned exactly
    # at a buried-mode zero, so validate brackets, not its value at the zero.
    if len(roots):
        gap = matching.separation(roots)
        width = np.minimum(5e-12 * np.maximum(abs(roots), 1e-12), 0.001 * gap)
        left = np.maximum(lo, roots - width)
        right = np.minimum(hi, roots + width)
        phases = _elastic_phase(profile, np.r_[left, right], w, options, 0.5)
        ranks = np.arange(len(roots)) * np.pi
        if np.any(phases[: len(roots)] < ranks - 1e-8) or np.any(
            phases[len(roots) :] > ranks + 1e-8
        ):
            raise LoveError("Love root interval changed under phase refinement")
    return roots, {
        "count": len(roots),
        "cutoff_modes": cutoff,
        "phase_evaluations": len(cache),
        "phase_refinement_passed": True,
    }


def _continue_roots(profile, seeds, w, damping, options, step_factor=1.0):
    try:
        return matching.continue_modes(profile, w, damping, seeds, options, step_factor)
    except (ValueError, np.linalg.LinAlgError) as error:
        raise LoveError(str(error)) from error


@dataclass
class LoveModeResult:
    """Checked SH/Love roots and transverse coefficients.

    Attributes
    ----------
    frequency : ndarray, shape (nf,)
        Positive frequencies, Hz.
    elastic_wavenumber, complex_wavenumber : ndarray, shape (nf,nm)
        Elastic seeds and accepted damped horizontal k in rad/m. Columns are local
        elastic speed ranks L0, L1, ... at each frequency, not global branch IDs.
    velocity, attenuation : ndarray
        Phase speed omega/Re(k), m/s, and spatial decay Im(k), Np/m.
    amplitude : dict
        amplitude['ut'] is abs(k*residue(G_SH)), for Love-only coefficient ranking.
    accepted : bool ndarray
        True only for verified decaying passive trapped modes.
    branch_status, messages : ndarray
        Per-slot status/reason: accepted, unranked, nondecaying, nonpassive,
        unresolved, or not_present. A resolved exclusion is not a numerical
        failure. 'unranked' marks a verified, accepted root (accepted=True) whose
        local elastic rank is ambiguous: it was recovered by frequency
        continuation and the lower- and higher-frequency directions assign it to
        different ranks. It is stored under the lower-frequency assignment.
    tracked_wavenumber : complex ndarray
        Diagnostic continuations including resolved exclusions; do not interpret
        excluded roots as accepted trapped modes.
    residual : ndarray
        Dimensionless interface singular-value ratios.
    profile, damping, options
        Input model, scalar fallback damping and LoveOptions.
    diagnostics, run_metadata : dict
        Numerical checks and calculation provenance.

    Notes
    -----
    The coefficient winner need not dominate a finite-offset record: propagation
    attenuation, spreading and interference also affect observed amplitude.
    """

    profile: object
    frequency: np.ndarray
    elastic_wavenumber: np.ndarray
    complex_wavenumber: np.ndarray
    amplitude: dict
    residual: np.ndarray
    accepted: np.ndarray
    messages: np.ndarray
    damping: float = 0.0
    options: LoveOptions = field(default_factory=LoveOptions)
    diagnostics: dict = field(default_factory=dict)
    run_metadata: dict = field(default_factory=dict)
    wave_family: str = "Love"
    branch_status: object = None
    tracked_wavenumber: object = None

    @property
    def velocity(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return 2 * np.pi * self.frequency[:, None] / self.complex_wavenumber.real

    @property
    def attenuation(self):
        return self.complex_wavenumber.imag

    def predominant(self, sensor="ut", gauge_length_m=None):
        """Select the largest verified transverse Love coefficient at each frequency.

        Parameters
        ----------
        sensor : {'ut'}, default 'ut'
            Transverse (+y) displacement coefficient. P-SV sensor keys are not valid.
        gauge_length_m : None
            Finite transverse strain gauges are not implemented; leave this as None.

        Returns
        -------
        velocity : ndarray, shape (n_frequency,)
            Selected phase speed in m/s, NaN when no accepted mode exists.
        mode_index : ndarray, shape (n_frequency,)
            Zero-based local elastic Love rank (L0, L1, ...), NaN when absent.

        Notes
        -----
        This is Love-only coefficient ranking, not the maximum of a finite-offset
        full transverse record or a receiver-array dispersion image.
        """
        if sensor != "ut" or gauge_length_m is not None:
            raise ValueError("Love coefficients support point transverse motion (ut) only")
        values = self.amplitude["ut"]
        v = np.full(len(self.frequency), np.nan)
        rank = np.full(len(self.frequency), np.nan)
        for i, row in enumerate(values):
            usable = np.isfinite(row) & (row > 0) & self.accepted[i]
            if usable.any():
                j = int(np.argmax(np.where(usable, row, -np.inf)))
                v[i] = self.velocity[i, j]
                rank[i] = j
        return v, rank


def _solve_frequency(profile, w, frequency, damping, options, has_loss):
    """Solve one frequency by loss continuation; returns (row, discovery, ok).

    This is the 0.1.17 per-frequency procedure, moved here without change.
    """
    profile = profile.at_frequency(frequency, damping)
    ok = True
    seeds, discovery = _elastic_roots(profile, w, options)
    row = []
    stats = {}
    qs = None
    failure = "Love continuation returned no roots"
    path_failures = {}
    if len(seeds):
        try:
            qs, stats = _continue_roots(profile, seeds, w, damping, options)
            if has_loss:
                fine, checked = _continue_roots(profile, seeds, w, damping, options, 0.5)
                kc = np.array([matching.horizontal_k(profile, w, damping, 1.0, q) for q in qs])
                kf = np.array([matching.horizontal_k(profile, w, damping, 1.0, q) for q in fine])
                changes = abs(kc - kf) / np.maximum(abs(kf), np.finfo(float).tiny)
                qchanges = abs(qs - fine) / np.maximum(abs(fine) + abs(kf), np.finfo(float).tiny)
                path_change = np.maximum(changes, qchanges)
                for rank in np.flatnonzero(
                    ~np.isfinite(path_change) | (path_change > options.velocity_rtol)
                ):
                    path_failures[int(rank)] = (
                        "Love branch identity changed under continuation refinement"
                    )
                # A duplicate/ambiguous pair invalidates both members, not unrelated roots.
                if len(fine) > 1:
                    for values in (fine, kf):
                        distances = abs(values[:, None] - values[None, :])
                        np.fill_diagonal(distances, np.inf)
                        duplicate = distances <= 1e-10 * np.maximum(
                            abs(values[:, None]), abs(values[None, :])
                        )
                        for rank in np.flatnonzero(duplicate.any(axis=1)):
                            path_failures[int(rank)] = (
                                "Duplicate final Love root; branch identity is unresolved"
                            )
                qs = fine
                stats = {
                    "coarse": stats,
                    "fine": checked,
                    "relative_path_change": float(np.max(path_change)),
                    "relative_path_changes": path_change.tolist(),
                    "unresolved_mode_ranks": sorted(path_failures),
                }
        except LoveError as error:
            ok = False
            qs = None
            failure = str(error)
        for j, seed in enumerate(seeds):
            item = {
                "seed": float(seed),
                "k": complex(np.nan, np.nan),
                "tracked": complex(np.nan, np.nan),
                "qh": None,
                "coefficient": np.nan,
                "residual": np.nan,
                "accepted": False,
                "status": "unresolved",
                "message": "",
                "residue_error": None,
            }
            if qs is None:
                item["message"] = failure
            else:
                try:
                    boundary = matching.Boundary(profile, w, damping, 1.0, qs[j])
                    vector, residual = boundary.mode()
                    k = boundary.k
                    item.update(tracked=k, qh=complex(qs[j]), residual=float(residual))
                    if j in path_failures:
                        raise LoveError(path_failures[j])
                    if residual > options.residual_tolerance:
                        raise LoveError("SH interface residual did not converge")
                    if qs[j].real <= 1e-12 * max(abs(qs[j]), abs(k), 1e-12):
                        item.update(
                            status="nondecaying",
                            message="Resolved non-decaying/leaky-sheet continuation: Re(q_H)<=0; excluded from trapped Love modes",
                        )
                    elif k.imag < -1e-12 * abs(k):
                        item.update(
                            status="nonpassive",
                            message="Resolved nonpassive continuation: Im(k)<0; excluded from passive Love modes",
                        )
                    else:
                        if k.imag < 0:
                            k = complex(k.real, 0.0)
                        coefficient, error = matching.residue(boundary, vector, options)
                        item.update(
                            k=k,
                            tracked=k,
                            coefficient=coefficient,
                            accepted=True,
                            status="accepted",
                            message="accepted",
                            residue_error=error,
                        )
                except (ValueError, LoveError, np.linalg.LinAlgError) as error:
                    item.update(status="unresolved", message=str(error))
                    ok = False
            if item["status"] == "unresolved":
                ok = False
            row.append(item)
    discovery.update(
        frequency=float(frequency),
        continuation=stats,
        excluded_modes=sum(x["status"] in ("nondecaying", "nonpassive") for x in row),
    )
    return row, discovery, ok


_RESOLVED = ("accepted", "unranked", "nondecaying", "nonpassive")


def _classify_root(profile, w, damping, options, seed, q, label):
    """Build one slot from a corrected full-loss root, with the standard checks."""
    item = {
        "seed": float(seed),
        "k": complex(np.nan, np.nan),
        "tracked": complex(np.nan, np.nan),
        "qh": None,
        "coefficient": np.nan,
        "residual": np.nan,
        "accepted": False,
        "status": "unresolved",
        "message": "",
        "residue_error": None,
    }
    boundary = matching.Boundary(profile, w, damping, 1.0, q)
    vector, residual = boundary.mode()
    k = boundary.k
    item.update(tracked=k, qh=complex(q), residual=float(residual))
    if residual > options.residual_tolerance:
        raise LoveError("SH interface residual did not converge")
    if q.real <= 1e-12 * max(abs(q), abs(k), 1e-12):
        item.update(
            status="nondecaying",
            message="Resolved non-decaying/leaky-sheet continuation: Re(q_H)<=0; excluded from trapped Love modes (frequency-continuation recovery)",
        )
    elif k.imag < -1e-12 * abs(k):
        item.update(
            status="nonpassive",
            message="Resolved nonpassive continuation: Im(k)<0; excluded from passive Love modes (frequency-continuation recovery)",
        )
    else:
        if k.imag < 0:
            k = complex(k.real, 0.0)
        coefficient, error = matching.residue(boundary, vector, options)
        if label:
            item.update(
                k=k,
                tracked=k,
                coefficient=coefficient,
                accepted=True,
                status="accepted",
                message="accepted (frequency-continuation recovery; both directions assign this rank)",
                residue_error=error,
            )
        else:
            item.update(
                k=k,
                tracked=k,
                coefficient=coefficient,
                accepted=True,
                status="unranked",
                message="verified root recovered by frequency continuation; local rank ambiguous (directions disagree); stored under the lower-frequency assignment",
                residue_error=error,
            )
    return item


def _side_roots(profile, frequency, damping, options, has_loss, step, sign, count):
    """Predict and correct all full-loss roots at frequency from one side."""
    near = []
    for multiple in (2.0, 1.0):
        row, _check, _ok = _solve_frequency(
            profile,
            2 * np.pi * frequency * (1 + sign * multiple * step),
            frequency * (1 + sign * multiple * step),
            damping,
            options,
            has_loss,
        )
        if len(row) != count or any(x["status"] not in _RESOLVED or x["qh"] is None for x in row):
            return None, "neighbour frequency not fully resolved or mode count differs"
        near.append(np.array([x["qh"] for x in row], complex))
    predicted = 2 * near[1] - near[0]
    w = 2 * np.pi * frequency
    try:
        corrected = [matching.polish(profile, w, damping, 1.0, q, options)[0] for q in predicted]
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        return None, "correction failed: " + str(error)
    corrected = np.asarray(corrected, complex)
    gap = matching.separation(predicted)
    if np.any(~np.isfinite(corrected)) or np.any(abs(corrected - predicted) > 0.2 * gap):
        return None, "correction left its root neighbourhood"
    if count > 1 and np.any(matching.separation(corrected) < 0.25 * gap):
        return None, "two predictions converged to one root"
    return corrected, "ok"


def _rescue_frequency(profile, frequency, damping, options, has_loss, row):
    """Recover unresolved slots by verified two-sided frequency continuation.

    Returns (new_row or None, diagnostics). Resolved slots of the original
    row are kept unchanged and must coincide with the recovered root set.
    """
    w = 2 * np.pi * frequency
    count = len(row)
    attempts = []
    sides = {}
    # Each direction uses the smallest listed offset whose two neighbours are fully
    # resolved with the same mode count (a mode may appear on one side only).
    for name, sign in (("below", -1.0), ("above", 1.0)):
        for step in options.frequency_rescue_steps:
            roots, reason = _side_roots(
                profile, frequency, damping, options, has_loss, step, sign, count
            )
            attempts.append({"step": step, "side": name, "result": reason})
            if roots is not None:
                sides[name] = (step, roots)
                break
        if name not in sides:
            return None, {"applied": False, "attempts": attempts}
    (step_below, below), (step_above, above) = sides["below"], sides["above"]
    kb = np.array([matching.horizontal_k(profile, w, damping, 1.0, q) for q in below])
    ka = np.array([matching.horizontal_k(profile, w, damping, 1.0, q) for q in above])
    distance = abs(kb[:, None] - ka[None, :]) / np.maximum(abs(kb[:, None]), np.finfo(float).tiny)
    pair = np.argmin(distance, axis=1)
    if len(set(pair.tolist())) != count or np.any(
        distance[np.arange(count), pair] > options.velocity_rtol
    ):
        attempts.append({"side": "both", "result": "the two directions give different root sets"})
        return None, {"applied": False, "attempts": attempts}
    used = set()
    for x in row:
        if x["status"] in _RESOLVED:
            d = abs(kb - x["tracked"]) / abs(x["tracked"])
            m = int(np.argmin(d))
            if d[m] > options.velocity_rtol or m in used:
                attempts.append(
                    {
                        "side": "both",
                        "result": "recovered set disagrees with a loss-continuation root",
                    }
                )
                return None, {"applied": False, "attempts": attempts}
            used.add(m)
    new_row = []
    recovered = []
    unranked = []
    for j, x in enumerate(row):
        if x["status"] in _RESOLVED:
            new_row.append(x)
            continue
        if j in used:
            attempts.append(
                {
                    "side": "both",
                    "result": "recovered root of this rank is already claimed by a loss-continuation root",
                }
            )
            return None, {"applied": False, "attempts": attempts}
        used.add(j)
        try:
            item = _classify_root(
                profile.at_frequency(frequency, damping),
                w,
                damping,
                options,
                x["seed"],
                below[j],
                bool(pair[j] == j),
            )
        except (ValueError, LoveError, np.linalg.LinAlgError) as error:
            attempts.append(
                {"side": "both", "result": "recovered root failed checks: " + str(error)}
            )
            return None, {"applied": False, "attempts": attempts}
        new_row.append(item)
        recovered.append(j)
        if item["status"] == "unranked":
            unranked.append(j)
    attempts.append({"side": "both", "result": "recovered"})
    return new_row, {
        "applied": True,
        "step_below": step_below,
        "step_above": step_above,
        "recovered_ranks": recovered,
        "unranked_ranks": unranked,
        "attempts": attempts,
    }


@controlled
def compute_love_modes(
    profile, frequencies, *, damping=0.0, options=None, strict=True, control=None
):
    """Calculate trapped SH/Love modes with checked elastic counts and loss paths.

    Parameters
    ----------
    profile : SeabedProfile
        Isotropic layered solids, with optional inviscid water; depth z is
        positive downward from the seabed/free surface.
    frequencies : array_like, shape (nf,)
        Positive finite frequencies f in Hz. Omega=2*pi*f is angular frequency
        in rad/s. Input order and repeated frequencies are preserved.
    damping : float, optional
        Default: 0.0.
        Nonnegative dimensionless fallback D for materials without explicit
        dp/ds. Per-material P/S ratios override it. Modal solvers default to 0;
        synthesis requires explicit ratios or a scalar for unspecified solids.
        Use zero for elastic material.
    options : LoveOptions or None, optional
        Default: None.
        Root/count/refinement limits; None uses defaults and automatically
        counts all modes. Strict failures retain a partial result in
        LoveError.result.
    strict : bool, optional
        Default: True.
        True raises on unresolved numerical failures; False returns explicit
        failed slots/diagnostics. A returned partial result is not a passed
        accuracy check.
    control : RunControl or None, optional
        Default: None.
        Optional progress, cancellation and cooperative time limit; None adds no
        external control.

    Returns
    -------
    LoveModeResult
        Accepted speed c=omega/Re(k), attenuation Im(k), coefficient magnitudes and per-mode status. Resolved non-decaying roots are retained as diagnostic exclusions.

    Notes
    -----
    Checked Love modes using stable interfaces and collective loss tracking.

    Elastic seeds are counted/bracketed by SH phase. Every loss step has
    one-to-one predictor/corrector checks; a second half-step path verifies
    final branch identity. Signed half-space q makes cutoff crossings regular.
    Decaying passive modes populate complex_wavenumber and coefficients.
    Resolved non-decaying/leaky-sheet continuations are explicitly excluded,
    with their roots retained in tracked_wavenumber and branch_status. They
    do not constitute numerical failure. Unresolved branches do: strict=True
    raises LoveError carrying the partial result. No unresolved or duplicate
    root is silently accepted. max_modes=None uses the actual counted modes.

    Coefficients are |k residue(G_SH)| and rank Love contributions only.
    Inviscid water leaves this SH problem unchanged. Per-material ds overrides
    scalar damping; unlike synthetic records, scalar damping defaults to zero.
    """
    options = LoveOptions() if options is None else options
    if not isinstance(options, LoveOptions):
        raise TypeError("options must be LoveOptions")
    if 2 * len(profile.layers) + 1 > options.max_boundary_unknowns:
        raise LoveError("SH interface unknown limit exceeded")
    strict = _boolean(strict, "strict")
    damping = _damping_ratio(damping)
    # Retain scalar convenience while checking each value before coercion.
    if np.isscalar(frequencies):
        frequencies = [frequencies]
    try:
        f = np.array([_positive_scalar(v, "frequencies") for v in frequencies], dtype=float)
    except TypeError as error:
        raise ValueError("frequencies must be a nonempty sequence of positive Hz") from error
    if not f.size:
        raise ValueError("frequencies must be a nonempty sequence of positive Hz")
    rows = []
    cache = {}
    all_ok = True
    # Only shear loss drives the SH continuation. Reference phase speeds
    # must not be used as storage speeds to decide whether loss is present.
    has_loss = any(
        (damping if m.ds is None else m.ds) > 0 for m in profile.layers + (profile.halfspace,)
    )
    distinct = len(np.unique(f))
    for i, frequency in enumerate(f):
        if float(frequency) in cache:
            rows.append(cache[float(frequency)])
            continue
        progress = dict(
            frequency=float(frequency), index=len(cache), count=distinct,
            input_index=i, requested_rows=len(f),
        )
        checkpoint("love_frequency_started", **progress)
        w = 2 * np.pi * frequency
        if not np.isfinite(w):
            raise ValueError("frequency is too large")
        row, discovery, ok = _solve_frequency(profile, w, frequency, damping, options, has_loss)
        if any(x["status"] == "unresolved" for x in row) and options.frequency_rescue_steps:
            recovered, rescue = _rescue_frequency(
                profile, frequency, damping, options, has_loss, row
            )
            if recovered is not None:
                row = recovered
            discovery["frequency_rescue"] = rescue
            discovery["excluded_modes"] = sum(
                x["status"] in ("nondecaying", "nonpassive") for x in row
            )
        # Every per-frequency failure is recorded as an unresolved slot.
        ok = not any(x["status"] == "unresolved" for x in row)
        if not ok:
            all_ok = False
        item = (row, discovery)
        rows.append(item)
        cache[float(frequency)] = item
        checkpoint("love_frequency_finished", **progress)
    width = max(len(row) for row, check in rows)
    shape = (len(f), width)
    elastic = np.full(shape, np.nan)
    ks = np.full(shape, complex(np.nan, np.nan))
    tracked = ks.copy()
    coeff = np.full(shape, np.nan)
    residual = np.full(shape, np.nan)
    accepted = np.zeros(shape, bool)
    messages = np.full(shape, "not present", object)
    status = np.full(shape, "not_present", object)
    for i, (row, _check) in enumerate(rows):
        for j, x in enumerate(row):
            elastic[i, j] = x["seed"]
            ks[i, j] = x["k"]
            tracked[i, j] = x["tracked"]
            coeff[i, j] = x["coefficient"]
            residual[i, j] = x["residual"]
            accepted[i, j] = x["accepted"]
            messages[i, j] = x["message"]
            status[i, j] = x["status"]
    from .version import __version__

    diagnostics = {
        "accuracy": {
            "converged": all_ok,
            "method": "refined Sturm brackets, stable SH interfaces, per-branch verified collective signed-q paths and residue-integral checks",
        },
        "frequencies": [check for row, check in rows],
        "mode_checks": [
            [
                {
                    "accepted": x["accepted"],
                    "status": x["status"],
                    "message": x["message"],
                    "residue_check_change": x["residue_error"],
                    "halfspace_q": None if x["qh"] is None else [x["qh"].real, x["qh"].imag],
                }
                for x in row
            ]
            for row, check in rows
        ],
    }
    result = LoveModeResult(
        profile=profile,
        frequency=f.copy(),
        elastic_wavenumber=elastic,
        complex_wavenumber=ks,
        amplitude={"ut": coeff},
        residual=residual,
        accepted=accepted,
        messages=messages,
        damping=float(damping),
        options=options,
        diagnostics=diagnostics,
        run_metadata={
            "version": __version__,
            "options": asdict(options),
            "water_SH_traction": "zero; inviscid slip",
            "coefficient_definition": "abs(k * residue(G_SH)); Love-only ranking",
            "unique_frequency_count": len(cache),
            "exclusion_policy": "resolved non-decaying/nonpassive continuations are retained as diagnostics, not accepted trapped modes",
            "failure_policy": "final path discrepancies and coefficient failures are local to their branches; a frequency with unresolved slots is retried by verified two-sided frequency continuation; roots whose local rank differs between directions are accepted as unranked; slots that remain unresolved fail strict checks",
        },
        branch_status=status,
        tracked_wavenumber=tracked,
    )
    if strict and not all_ok:
        raise LoveError(
            "One or more Love branches remain numerically unresolved; inspect result.messages",
            result,
        )
    return result


@dataclass
class LoveModeShape:
    """Relative transverse eigenfunction returned by love_mode_shape.

    Attributes
    ----------
    depth : ndarray
        Metres below seabed, increasing downward.
    ut, traction : complex ndarray
        Transverse displacement normalized to max(abs(ut))=1 and traction with the
        same normalization (stress per unit displacement scale, Pa/m). Absolute
        source strength and cylindrical spreading are not included.
    frequency_hz : float
        Selected frequency in Hz.
    wavenumber : complex
        Accepted k, rad/m.
    mode_index : int
        Zero-based local elastic rank.
    """

    depth: np.ndarray
    ut: np.ndarray
    traction: np.ndarray
    frequency_hz: float
    wavenumber: complex
    mode_index: int


def love_mode_shape(result, *, frequency_index=0, mode_index=0, max_depth=None, points=401):
    """Reconstruct a stable relative transverse mode shape in the solid.

    Parameters
    ----------
    result : LoveModeResult
        Accepted Love roots; the selected slot must have accepted=True.
    frequency_index : int, optional
        Default: 0.
        Zero-based frequency row index, not a frequency in Hz.
    mode_index : int, optional
        Default: 0.
        Zero-based local elastic rank (0 is the slowest elastic seed at that
        frequency), not a globally tracked branch identity.
    max_depth : float or None, optional
        Default: None.
        Maximum plotted depth in metres below seabed. Must extend below all
        finite layers. None chooses a display depth automatically.
    points : int, optional
        Default: 401.
        Base uniformly spaced depth samples, >=3. Interfaces and layer-
        resolution samples are added automatically.

    Returns
    -------
    LoveModeShape
        depth (m), complex ut normalized so max(abs(ut))=1, and equally scaled traction. These are relative eigenfunctions, not force-calibrated amplitudes.

    Notes
    -----
    Stable interface-matched transverse shape, normalized over displayed depth.
    """
    if not isinstance(result, LoveModeResult):
        raise TypeError("result must be LoveModeResult")
    for value, name, limit in [
        (frequency_index, "frequency_index", len(result.frequency)),
        (mode_index, "mode_index", result.accepted.shape[1]),
    ]:
        if _integer_count(value, name, minimum=0) >= limit:
            raise ValueError(name + " is outside the result")
    frequency_index = int(frequency_index)
    mode_index = int(mode_index)
    if not result.accepted[frequency_index, mode_index]:
        raise LoveError("Selected Love mode is not accepted")
    points = _integer_count(points, "points", minimum=3)
    p = result.profile
    k = result.complex_wavenumber[frequency_index, mode_index]
    f = result.frequency[frequency_index]
    w = 2 * np.pi * f
    p = p.at_frequency(f, result.damping)
    mu = _material(p.halfspace, result.damping, 1.0)
    qh = _q([k], w, mu, p.halfspace.density)[0]
    boundary = matching.Boundary(p, w, result.damping, 1.0, qh)
    vector, _residual = boundary.mode()
    base = sum(layer.thickness for layer in p.layers)
    end = (
        base + max(10.0, 3 / max(qh.real, 1e-12))
        if max_depth is None
        else _positive_scalar(max_depth, "max_depth")
    )
    if not np.isfinite(end) or end <= base:
        raise ValueError("max_depth must extend below all finite layers")
    depth = list(np.linspace(0, end, int(points)))
    top = 0.0
    for layer, _shear, q, _norm, _fields in boundary.layers:
        n = max(12, int(np.ceil(abs(q * layer.thickness) * 8 / np.pi)))
        if n > result.options.max_phase_steps:
            raise LoveError("Love shape sampling work limit exceeded")
        depth.extend(np.linspace(top, top + layer.thickness, n + 1))
        top += layer.thickness
    depth = np.unique(depth)
    ut, traction = boundary.fields(vector, depth)
    peak = np.max(abs(ut))
    if not np.isfinite(peak) or peak == 0:
        raise LoveError("Degenerate SH eigenfunction")
    phase = np.exp(-1j * np.angle(ut[np.argmax(abs(ut))]))
    ut = ut / peak * phase
    traction = traction / peak * phase
    return LoveModeShape(depth, ut, traction, float(f), complex(k), int(mode_index))
