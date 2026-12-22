# SPDX-License-Identifier: GPL-3.0-or-later
"""Continuum boundary matching and physical displacement shapes.

Independent of the thin-layer assembly, PMDL and eigensolver. Homogeneous
layers use analytic P/S solutions referenced to opposite layer faces, so
propagation uses decaying exponentials. Water is an explicit boundary
unknown: no tanh impedance poles. The same isotropic constitutive law and
profile definitions are shared with the library.

This is a local complex-root solver: guesses identify the modes to refine.
It does not discover missing modes or certify mode completeness, predominant
coefficients, or material-parameter uncertainty. Accepted roots require a
small boundary residual, limited correction and separation from other seeds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import scipy.linalg as la
from scipy.optimize import root

from . import control as _control
from ._waveform_checks import real_coordinates
from .control import checkpoint, controlled
from .profile import (
    SeabedProfile,
    _boolean,
    _damping_ratio,
    _integer_count,
    _positive_scalar,
    _real_scalar,
    complex_speeds,
)
from .provenance import run_metadata

# Preserve the historical continuum.CalculationInterrupted exception type.
CalculationInterrupted = _control.CalculationInterrupted


@dataclass(frozen=True)
class ContinuumOptions:
    """Acceptance limits for local continuum root refinement.
    
    Parameters
    ----------
    residual_tolerance : float, default 1e-9
        Maximum scaled boundary singular-value ratio.
    max_relative_shift : float, default .02
        Maximum abs(k_refined-k_seed)/abs(k_seed), less than one.
    branch_fraction : float, default .45
        Additional correction radius as a fraction of nearest distinct seed gap;
        must be less than .5 to avoid overlapping seed neighbourhoods.
    max_evaluations : int, default 160
        Root-solver work limit.
    max_unknowns : int, default 402
        Maximum continuum interface-system dimension.
    velocity_rtol : float, default 1e-4
        Relative phase-speed comparison target.
    attenuation_rtol : float, default 1e-3
        Relative attenuation comparison target.
    attenuation_atol_over_k : float, default 1e-8
        Additional allowed attenuation difference divided by abs(Re(k_seed)).
    
    Notes
    -----
    This solver checks supplied seeds, not completeness or modal coefficients.
    """

    residual_tolerance: float = 1e-9
    max_relative_shift: float = 0.02
    branch_fraction: float = 0.45
    max_evaluations: int = 160
    max_unknowns: int = 402
    velocity_rtol: float = 1e-4
    attenuation_rtol: float = 1e-3
    attenuation_atol_over_k: float = 1e-8

    def __post_init__(self):
        for name in (
            "residual_tolerance",
            "max_relative_shift",
            "branch_fraction",
            "velocity_rtol",
            "attenuation_rtol",
            "attenuation_atol_over_k",
        ):
            object.__setattr__(self, name, _positive_scalar(getattr(self, name), name))
        if self.max_relative_shift >= 1 or self.branch_fraction >= 0.5:
            raise ValueError("max_relative_shift must be < 1; branch_fraction must be < 0.5")
        for name in ("max_evaluations", "max_unknowns"):
            object.__setattr__(self, name, _integer_count(getattr(self, name), name, 2))


@dataclass
class ContinuumResult:
    profile: SeabedProfile
    frequency: np.ndarray
    seed_wavenumber: np.ndarray
    complex_wavenumber: np.ndarray
    accepted: np.ndarray
    residual: np.ndarray
    relative_shift: np.ndarray
    messages: np.ndarray
    damping: float = 0.0
    options: ContinuumOptions = field(default_factory=ContinuumOptions)
    run_metadata: dict = field(default_factory=dict)

    @property
    def velocity(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            return 2 * np.pi * self.frequency[:, None] / self.complex_wavenumber.real

    @property
    def attenuation(self):
        return self.complex_wavenumber.imag

    @property
    def relative_velocity_error(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            original = 2 * np.pi * self.frequency[:, None] / self.seed_wavenumber.real
            return np.abs(original / self.velocity - 1)

    @property
    def attenuation_error(self):
        return np.abs(self.seed_wavenumber.imag - self.attenuation)

    @property
    def agreement(self):
        allowance = self.options.attenuation_rtol * np.abs(
            self.attenuation
        ) + self.options.attenuation_atol_over_k * np.abs(self.complex_wavenumber.real)
        return (
            self.accepted
            & (self.relative_velocity_error <= self.options.velocity_rtol)
            & (self.attenuation_error <= allowance)
        )


class ContinuumError(RuntimeError):
    def __init__(self, message, result=None):
        super().__init__(message)
        self.result = result


def _outgoing_sqrt(value):
    q = complex(np.sqrt(complex(value)))
    if abs(q.real) <= 1e-12 * abs(q) and q.imag > 0:
        q = -q
    return q


def _basis(material, k, w, traction_scale, damping):
    # Haskell (1953), Sec. 2 (METHODS.md). Use P and SV potentials with
    # exp(i*k*x-i*w*t) and scale tractions to condition the boundary system.
    vp, vs = complex_speeds(material, damping)
    mu = material.density * vs * vs
    p = _outgoing_sqrt(k * k - (w / vp) ** 2)
    s = _outgoing_sqrt(k * k - (w / vs) ** 2)
    t = 2 * mu * k * k - material.density * w * w
    columns = []
    for direction in (-1, 1):
        P = np.array([1j * k, direction * p, 2j * mu * k * direction * p, t], complex)
        S = np.array([-direction * s, 1j * k, -t, 2j * mu * k * direction * s], complex)
        E = np.column_stack((P, S))
        E[2:] /= traction_scale
        scale = np.max(np.abs(E), axis=0)
        if not np.all(np.isfinite(scale)) or np.any(scale == 0):
            raise ContinuumError("Non-finite or degenerate plane-wave basis")
        columns.append(E / scale)
    return columns[0], columns[1], np.array([p, s])


def _layer_fields(data, depths):
    """Bounded face-referenced waves, with a regular basis at q=0."""
    down, up, q, h, k, mu, t, traction_scale, normalization = data
    z = np.asarray(depths, float)
    fields = np.empty((len(z), 4, 4), complex)
    fields[:, :, :2] = down[None, :, :] * np.exp(-z[:, None] * q)[:, None, :]
    fields[:, :, 2:] = up[None, :, :] * np.exp(-(h - z[:, None]) * q)[:, None, :]
    u = z - h / 2
    for wave in range(2):
        if abs(q[wave] * h) >= 1e-3:
            continue
        v = q[wave]
        x = v * u
        C = np.cosh(x)
        S = np.empty_like(x)
        small = np.abs(x) < 1e-5
        S[small] = u[small] * (1 + x[small] ** 2 / 6 + x[small] ** 4 / 120)
        if (~small).any():
            S[~small] = np.sinh(x[~small]) / v
        common = np.exp(-v * h / 2)
        if wave == 0:
            even = np.column_stack((1j * k * C, v * v * S, 2j * mu * k * v * v * S, t * C))
            odd = np.column_stack((1j * k * S, C, 2j * mu * k * C, t * S))
        else:
            even = np.column_stack((-v * v * S, 1j * k * C, -t * C, 2j * mu * k * v * v * S))
            odd = np.column_stack((-C, 1j * k * S, -t * S, 2j * mu * k * C))
        even[:, 2:] /= traction_scale
        odd[:, 2:] /= traction_scale
        fields[:, :, wave] = even * common
        fields[:, :, wave + 2] = odd * common
    return fields / normalization[None, None, :]


def _layer_data(material, k, w, traction_scale, damping):
    down, up, q = _basis(material, k, w, traction_scale, damping)
    _vp, vs = complex_speeds(material, damping)
    mu = material.density * vs * vs
    data = (
        down,
        up,
        q,
        material.thickness,
        k,
        mu,
        2 * mu * k * k - material.density * w * w,
        traction_scale,
        np.ones(4),
    )
    ends = _layer_fields(data, [0.0, material.thickness])
    normalization = np.max(np.abs(ends), axis=(0, 1))
    if not np.isfinite(normalization).all() or np.any(normalization == 0):
        raise ContinuumError("Degenerate finite-layer basis")
    return data[:-1] + (normalization,)


def _water_terms(water, k, w, traction_scale):
    q = _outgoing_sqrt(k * k - (w / water.sound_speed) ** 2)
    x = q * water.depth
    shift = abs(x.real)
    if abs(x) < 1e-5:
        C = (1 + x * x / 2 + x**4 / 24) * np.exp(-shift)
        S = (water.depth * (1 + x * x / 6 + x**4 / 120)) * np.exp(-shift)
    else:
        a, b = np.exp(x - shift), np.exp(-x - shift)
        C = (a + b) / 2
        S = (a - b) / (2 * q)
    return C, water.density * w * w * S / traction_scale


def _boundary(profile, k, w, damping=0.0, return_basis=False):
    profile = profile.at_frequency(w / (2 * np.pi), damping)
    n = len(profile.layers)
    water = profile.water
    size = 4 * n + 2 + (water is not None)
    G = np.zeros((size, size), complex)
    scale = profile.halfspace.density * profile.halfspace.vs * w
    tops = []
    bottoms = []
    bases = []
    for layer in profile.layers:
        data = _layer_data(layer, k, w, scale, damping)
        ends = _layer_fields(data, [0.0, layer.thickness])
        tops.append(ends[0])
        bottoms.append(ends[1])
        bases.append(data)
    down, up, q = _basis(profile.halfspace, k, w, scale, damping)
    hs = down
    top = tops[0] if n else hs
    top_width = 4 if n else 2
    G[0, :top_width] = top[2]
    G[1, :top_width] = top[3]
    if water is not None:
        C, P = _water_terms(water, k, w, scale)
        G[1, -1] = P
        G[2, :top_width] = top[1]
        G[2, -1] = -C
    for i in range(n):
        rows = slice(2 + (water is not None) + 4 * i, 6 + (water is not None) + 4 * i)
        G[rows, 4 * i : 4 * i + 4] = bottoms[i]
        if i + 1 < n:
            G[rows, 4 * i + 4 : 4 * i + 8] = -tops[i + 1]
        else:
            G[rows, 4 * n : 4 * n + 2] = -hs
    if not np.isfinite(G).all():
        raise ContinuumError("Non-finite boundary matrix")
    if return_basis:
        return G, bases, (down, up, q), scale
    return G


def _scales(G):
    left = np.ones(len(G))
    right = np.ones(len(G))
    A = np.abs(G)
    for _ in range(4):
        left /= np.maximum((A * left[:, None] * right).max(axis=1), 1e-200)
        right /= np.maximum((A * left[:, None] * right).max(axis=0), 1e-200)
    return left, right


def _one_root(profile, guess, w, damping, options, radius):
    initial = _boundary(profile, guess, w, damping)
    left, right = _scales(initial)

    def matrix(k):
        return left[:, None] * _boundary(profile, k, w, damping) * right

    _initial_sign, initial_log = np.linalg.slogdet(matrix(guess))
    if not np.isfinite(initial_log):
        singular = la.svdvals(matrix(guess), check_finite=False)
        residual = float(singular[-1] / singular[0])
        if residual <= options.residual_tolerance and guess.imag >= 0:
            return guess, residual, 0.0
        raise ContinuumError("Singular initial boundary representation")

    def fun(x):
        checkpoint()
        if not np.isfinite(x).all():
            raise ContinuumError("Non-finite root iterate")
        sign, logabs = np.linalg.slogdet(matrix(guess * (1 + complex(*x))))
        if sign == 0:
            return [0.0, 0.0]
        if not np.isfinite(logabs) or logabs - initial_log > 600:
            raise ContinuumError("Boundary determinant overflow during root iteration")
        value = sign * np.exp(logabs - initial_log)
        return [value.real, value.imag]

    attempts = []
    for method in ("hybr", "lm"):
        settings = (
            {"maxfev": options.max_evaluations}
            if method == "hybr"
            else {"maxiter": options.max_evaluations}
        )
        try:
            solved = root(fun, [0.0, 0.0], method=method, tol=1e-11, options=settings)
            candidate = guess * (1 + complex(*solved.x))
            if not np.isfinite(candidate) or candidate.real <= 0:
                raise ContinuumError("Root has a non-positive real wavenumber")
            if profile.max_damping(damping) == 0 and abs(candidate.imag) < 1e-9 * candidate.real:
                candidate = complex(candidate.real, 0.0)
            if candidate.imag < 0:
                raise ContinuumError("Root has negative spatial attenuation")
            singular = la.svdvals(matrix(candidate), check_finite=False)
            residual = float(singular[-1] / singular[0])
            correction = abs(candidate - guess)
            shift = float(correction / abs(guess))
            if residual <= options.residual_tolerance and correction <= radius:
                return candidate, residual, shift
            attempts.append(f"{method}: residual {residual:.3g}, relative shift {shift:.3g}")
        except (ValueError, la.LinAlgError, ContinuumError) as error:
            attempts.append(method + ": " + str(error))
    raise ContinuumError("Reference root rejected; " + "; ".join(attempts))


@controlled
def solve_continuum_modes(
    profile,
    frequencies,
    wavenumber_guesses,
    *,
    damping=0.0,
    options=None,
    strict=True,
    control=None,
):
    """Refine complex-wavenumber seeds using analytic continuum interfaces.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic layered solids, with optional inviscid water; depth z is
        positive downward from the seabed/free surface.
    frequencies : array_like, shape (nf,)
        Positive finite frequencies f in Hz. Omega=2*pi*f is angular frequency
        in rad/s. Input order and repeated frequencies are preserved.
    wavenumber_guesses : complex ndarray, shape (nf, nm)
        Root seeds in rad/m with positive real part; NaN marks empty slots. Real
        part controls phase, imaginary part attenuation.
    damping : float, optional
        Default: 0.0.
        Nonnegative dimensionless fallback D for materials without explicit
        dp/ds. Per-material P/S ratios override it. Modal solvers default to 0;
        synthesis requires explicit ratios or a scalar for unspecified solids.
        Use zero for elastic material.
    options : ContinuumOptions or None, optional
        Default: None.
        Limits on residual, seed displacement and neighbour separation; None
        uses defaults.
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
    ContinuumResult
        Accepted complex k (rad/m), residuals, shifts and explicit failure messages. This local solve does not discover missing modes.
    
    Notes
    -----
    Refine complex-wavenumber guesses using continuum boundary matching.
    
    Guesses have shape (frequency, mode); NaN slots are retained. There is
    no depth mesh or PMDL. This is local refinement, not a global mode scan.
    ``strict=False`` returns explicit failures; failed slots have NaN outputs.
    """
    options = ContinuumOptions() if options is None else options
    if not isinstance(options, ContinuumOptions):
        raise TypeError("options must be ContinuumOptions")
    strict = _boolean(strict, "strict")
    f = real_coordinates(frequencies, "frequencies").copy()
    if f.ndim != 1 or not len(f) or not np.isfinite(f).all() or np.any(f <= 0):
        raise ValueError("frequencies must be a nonempty positive finite 1D array")
    damping = _damping_ratio(damping)
    raw = np.asarray(wavenumber_guesses)
    if raw.dtype.kind not in "iufc" or (
        not isinstance(wavenumber_guesses, np.ndarray)
        and any(isinstance(v, (bool, np.bool_)) for v in np.asarray(wavenumber_guesses, object).flat)
    ):
        raise ValueError("wavenumber_guesses must be numeric, without booleans.")
    guesses = raw.astype(complex, copy=True)
    if guesses.ndim == 1 and len(f) == 1:
        guesses = guesses[None, :]
    if guesses.ndim != 2 or guesses.shape[0] != len(f):
        raise ValueError("guesses must have shape (frequency, mode)")
    if np.isinf(guesses).any() or np.any(guesses.real[np.isfinite(guesses)] <= 0):
        raise ValueError("guesses must have positive real wavenumbers or NaN slots")
    size = 4 * len(profile.layers) + 2 + (profile.water is not None)
    if size > options.max_unknowns:
        raise ValueError(
            f"Continuum boundary system needs {size} unknowns; limit is {options.max_unknowns}"
        )
    accepted = np.zeros(guesses.shape, bool)
    values = np.full(guesses.shape, np.nan + 1j * np.nan)
    residual = np.full(guesses.shape, np.nan)
    shift = residual.copy()
    messages = np.full(guesses.shape, "no seed", dtype=object)
    reused = {}
    for i, fi in enumerate(f):
        key = (float(fi), guesses[i].tobytes())
        if key in reused:
            j = reused[key]
            for array in (accepted, values, residual, shift, messages):
                array[i] = array[j]
            continue
        reused[key] = i
        valid = np.flatnonzero(np.isfinite(guesses[i]))
        for j in valid:
            checkpoint(
                "continuum_mode_started",
                frequency=float(fi),
                frequency_index=i,
                mode=int(j),
                frequency_count=len(f),
            )
            guess = guesses[i, j]
            radius = options.max_relative_shift * abs(guess)
            other = guesses[i, valid[valid != j]]
            separation = np.abs(other - guess)
            separation = separation[separation > 1e-12 * abs(guess)]
            if len(separation):
                radius = min(radius, options.branch_fraction * float(separation.min()))
            try:
                value, res, change = _one_root(
                    profile, guess, 2 * np.pi * fi, damping, options, radius
                )
                previous = values[i, accepted[i]]
                if len(previous) and np.min(np.abs(previous - value)) <= 1e-8 * abs(value):
                    raise ContinuumError("Duplicate reference root; distinct seed modes collapsed")
                values[i, j] = value
                residual[i, j] = res
                shift[i, j] = change
                accepted[i, j] = True
                messages[i, j] = "accepted"
            except ContinuumError as error:
                messages[i, j] = str(error)
            checkpoint(
                "continuum_mode_finished",
                frequency=float(fi),
                frequency_index=i,
                mode=int(j),
                accepted=bool(accepted[i, j]),
            )
    result = ContinuumResult(
        profile,
        f.copy(),
        guesses.copy(),
        values,
        accepted,
        residual,
        shift,
        messages,
        float(damping),
        options,
        run_metadata(
            profile,
            "solve_continuum_modes",
            damping=float(damping),
            options=asdict(options),
            local_root_refinement=True,
            mode_completeness_checked=False,
        ),
    )
    failures = np.isfinite(guesses) & ~accepted
    if strict and failures.any():
        raise ContinuumError(f"{int(failures.sum())} continuum roots were not accepted", result)
    return result


def verify_modes(result, *, options=None, strict=True, control=None):
    """Check P-SV seeds with independent continuum boundary matching.
    
    Parameters
    ----------
    result : ModalResult
        P-SV result supplying the profile, frequencies and complex-wavenumber
        seeds.
    options : ContinuumOptions or None, optional
        Default: None.
        Optional local reference tolerances/work limits.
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
    ContinuumResult
        Local speed/attenuation comparison; predominant coefficients and completeness are not independently checked.
    
    Notes
    -----
    Use a ModalResult only for root seeds; solve continuum conditions independently.
    """
    damping = float((result.run_metadata or {}).get("settings", {}).get("damping", 0.0) or 0.0)
    return solve_continuum_modes(
        result.profile,
        result.frequency,
        result.complex_wavenumber,
        damping=damping,
        options=options,
        strict=strict,
        control=control,
    )


@dataclass
class ModeShape:
    frequency: float
    mode_index: int
    wavenumber: complex
    depth: np.ndarray
    ux: np.ndarray
    uz: np.ndarray
    txz: np.ndarray
    tzz: np.ndarray
    profile: SeabedProfile
    boundary_residual: float
    normalization: str = "max sqrt(|ux|^2 + |uz|^2) over sampled solid depths = 1"


def mode_shape(result, frequency_index, mode_index, depths=None, *, max_depth=None, samples=301):
    """Calculate relative P-SV displacement eigenfunctions at solid depths.
    
    Parameters
    ----------
    result : ContinuumResult
        Accepted independently refined continuum roots.
    frequency_index : int
        Zero-based frequency row index, not a frequency in Hz.
    mode_index : int
        Zero-based column of the original seed array. Seed order and empty
        columns are preserved. Use the parent modal result for elastic rank
        or branch identity when those are available.
    depths : array_like or None, optional
        Default: None.
        Strictly increasing nonnegative depths in m below seabed; supplied
        depths override max_depth and samples.
    max_depth : float or None, optional
        Default: None.
        Maximum plotted depth in metres below seabed. Must extend below all
        finite layers. None chooses a display depth automatically.
    samples : int, optional
        Default: 301.
        Base uniform depth samples >=3 when depths=None; interfaces are added.
    
    Returns
    -------
    ModeShape
        Complex ux/uz and shear/normal tractions with one common displacement normalization. These are not absolute forced amplitudes.
    
    Notes
    -----
    Physical complex ux/uz at solid depths for an accepted continuum root.
    
    Both components share one normalization and phase. These are relative
    eigenfunctions, not displacement amplitudes for a specified force.
    Water motion is not plotted; depth zero is the seabed/free surface.
    """
    if not isinstance(result, ContinuumResult):
        raise TypeError("result must be a ContinuumResult")
    for value, name, size in (
        (frequency_index, "frequency_index", len(result.frequency)),
        (mode_index, "mode_index", result.accepted.shape[1]),
    ):
        if _integer_count(value, name, minimum=0) >= size:
            raise ValueError(name + " is out of range")
    i, j = int(frequency_index), int(mode_index)
    if not result.accepted[i, j]:
        raise ContinuumError("Mode shape requires an accepted continuum root")
    f = float(result.frequency[i])
    k = complex(result.complex_wavenumber[i, j])
    w = 2 * np.pi * f
    edges = np.r_[0.0, np.cumsum([layer.thickness for layer in result.profile.layers])]
    if depths is None:
        end = (
            max(30.0, edges[-1] + 2 * result.profile.halfspace.vs / f)
            if max_depth is None
            else _positive_scalar(max_depth, "max_depth")
        )
        if not np.isfinite(end) or end <= edges[-1]:
            raise ValueError("max_depth must extend below all finite layers")
        samples = _integer_count(samples, "samples", minimum=3)
        z = np.unique(np.r_[np.linspace(0, end, int(samples)), edges])
    else:
        z = real_coordinates(depths, "depths")
        if (
            z.ndim != 1
            or not len(z)
            or not np.isfinite(z).all()
            or np.any(z < 0)
            or np.any(np.diff(z) <= 0)
        ):
            raise ValueError("depths must be nonnegative finite and strictly increasing")
    G, bases, hs, scale = _boundary(result.profile, k, w, result.damping, return_basis=True)
    left, right = _scales(G)
    _, singular, Vh = la.svd(left[:, None] * G * right, check_finite=False)
    ratio = float(singular[-1] / singular[0])
    if ratio > result.options.residual_tolerance:
        raise ContinuumError("Mode-shape boundary residual exceeds tolerance")
    if singular[-2] / singular[0] < 1e-8:
        raise ContinuumError("Mode shape is ambiguous near a multiple boundary nullspace")
    coeff = right * Vh[-1].conj()
    field = np.empty((len(z), 4), complex)
    which = np.searchsorted(edges[1:], z, side="right")
    n = len(result.profile.layers)
    for m in range(n + 1):
        selected = which == m
        if not selected.any():
            continue
        zz = z[selected] - edges[m]
        if m < n:
            field[selected] = _layer_fields(bases[m], zz) @ coeff[4 * m : 4 * m + 4]
        else:
            down, _up, q = hs
            field[selected] = (np.exp(-zz[:, None] * q) * coeff[4 * n : 4 * n + 2]) @ down.T
    amplitude = float(np.max(np.sqrt(np.abs(field[:, 0]) ** 2 + np.abs(field[:, 1]) ** 2)))
    if not np.isfinite(amplitude) or amplitude == 0:
        raise ContinuumError("Zero or non-finite displacement shape")
    # Fix phase using the seabed vertical displacement; use the largest component if it is nodal.
    if n:
        surface = _layer_fields(bases[0], [0.0])[0] @ coeff[:4]
    else:
        surface = hs[0] @ coeff[:2]
    anchor = surface[1]
    if abs(anchor) < 1e-10 * amplitude:
        anchor = field[:, :2].ravel()[np.argmax(np.abs(field[:, :2]))]
    field *= np.exp(-1j * np.angle(anchor)) / amplitude
    return ModeShape(
        f,
        j,
        k,
        z.copy(),
        field[:, 0],
        field[:, 1],
        field[:, 2] * scale,
        field[:, 3] * scale,
        result.profile,
        ratio,
    )


def displacement_snapshot(shape, offsets, *, phase_radians=0.0):
    """Evaluate one relative modal plane-wave displacement snapshot.
    
    Parameters
    ----------
    shape : ModeShape
        Relative P-SV shape returned by mode_shape.
    offsets : array_like
        Nonnegative distances x from the phase origin, m.
    phase_radians : float, optional
        Default: 0.0.
        Snapshot phase in radians; 2*pi is one cycle. Fields use
        Re(u(z)*exp(i*k*x-i*phase)).
    
    Returns
    -------
    tuple
        Real ux, uz arrays shaped (n_depth,n_offset), including spatial attenuation; geometric spreading and absolute force strength are absent.
    
    Notes
    -----
    Relative single-mode plane-wave ux/uz over (depth, offset) at one phase.
    
    Includes exp(-Im(k)*x); excludes cylindrical spreading and source strength.
    x must be nonnegative. This is not a finite-difference wavefield simulation.
    """
    if not isinstance(shape, ModeShape):
        raise TypeError("shape must be a ModeShape")
    x = real_coordinates(offsets, "offsets")
    if (
        x.ndim != 1
        or not len(x)
        or not np.isfinite(x).all()
        or np.any(x < 0)
        or np.any(np.diff(x) <= 0)
    ):
        raise ValueError("offsets must be nonnegative finite and strictly increasing")
    phase_radians = _real_scalar(phase_radians, "phase_radians")
    wave = np.exp(1j * shape.wavenumber * x - 1j * phase_radians)
    return (shape.ux[:, None] * wave).real, (shape.uz[:, None] * wave).real
