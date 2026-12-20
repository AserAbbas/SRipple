# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact frequency-wavenumber seabed response (reference solver).

Used to validate the thin-layer solver and to synthesize seabed records.
Starting at the half-space, the solver updates the surface impedance
through each full layer using reflection matrices. The propagation factors
decay for evanescent waves. The water column enters as the
exact vertical stiffness rho_w w^2 tanh(nu H)/nu at the seabed.

Conventions: time dependence exp(-i w t), plane waves exp(i k x), z positive
downward. Positive material loss shifts the poles off the real axis.
At each frequency the same complex moduli are used for explicit material
ratios and for the scalar supplied to materials with missing ratios.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.special import j0

from . import _waveform_checks as checks_wave
from .control import checkpoint
from .profile import SeabedProfile, complex_speeds

__all__ = ["seabed_impedance", "vertical_green", "water_stiffness", "static_compliance",
           "synthetic_vertical_records", "hankel_amplitude", "ricker_spectrum", "to_time_domain"]


def _vsqrt(x):
    """Vertical wavenumber nu = sqrt(k^2 - (w/v)^2) on the radiating branch.

    With exp(-i w t) and z positive downward, a field exp(-nu z) must decay
    (Re nu > 0) or, when purely propagating, travel downward (nu = -i q, q > 0).
    The principal square root gives +i q for a real negative argument (exactly
    zero damping), i.e. an incoming wave; that case is flipped here so that
    D = 0 equals the physical limit D -> 0+.
    """
    nu = np.sqrt(np.asarray(x, complex))
    flip = (np.abs(nu.real) <= 1e-12 * np.abs(nu)) & (nu.imag > 0)
    return np.where(flip, -nu, nu)


def _eigvectors(k, w, vp, vs, rho, s):
    """Displacement-stress vectors [ux, uz, txz, tzz] of P and S plane waves
    with vertical dependence exp(s nu z)."""
    # Haskell (1953), Sec. 2 (METHODS.md). With exp(i*k*x-i*w*t),
    # x derivatives multiply by i*k and z derivatives by s*nu.
    mu = rho * vs * vs
    kb2 = (w / vs) ** 2
    nup = _vsqrt(k * k - (w / vp) ** 2 + 0j)
    nus = _vsqrt(k * k - kb2 + 0j)
    t = mu * (2 * k * k - kb2)
    P = np.stack([1j * k + 0 * nup, s * nup, 2j * mu * k * s * nup, t + 0j], -1)
    S = np.stack([-s * nus, 1j * k + 0 * nus, -t + 0j, 2j * mu * k * s * nus], -1)
    return P, S, nup, nus


def _wave_bases(k, w, vp, vs, density):
    """Build both directions with one square-root evaluation per wave type.

    Only the entries odd in the signed vertical exponent change. Keep
    the independent _eigvectors(..., +1) path for reference comparisons.
    """
    P, S, p, s = _eigvectors(k, w, vp, vs, density, -1)
    down = np.stack((P, S), -1)
    up = down.copy()
    up[:, 1:3, 0] *= -1
    up[:, 0, 1] *= -1
    up[:, 3, 1] *= -1
    return down, up, p, s


def _require_real(k, name: str) -> None:
    if np.iscomplexobj(k):
        raise TypeError(f"{name}: k must be real (complex wavenumbers are not supported here)")


def _complex_speeds(m, damping: float):
    """(vp, vs) of a Layer or HalfSpace as complex velocities, from the shared
    resolver ``profile.complex_speeds`` (material ratios or the same scalar law)."""
    return complex_speeds(m, damping)


def seabed_impedance(profile: SeabedProfile, k: np.ndarray, w: float, damping: float = 0.0,
                     max_step: float = 0.25) -> np.ndarray:
    """2x2 impedance Z(k) with traction = Z u at the top of the solid.
    ``damping`` applies to materials without their own dp/ds.

    Each layer is propagated exactly, in one step, by a reflection recursion
    that uses only decaying exponentials (no exp(+nu h) growth, so no overflow
    at large k). With down-going (exp(-nu z)) and up-going (exp(+nu z),
    referenced to the layer bottom) displacement/traction blocks Ud, Td, Uu, Tu
    and the impedance Zb below the layer:
        Rb = -(Tu - Zb Uu)^-1 (Td - Zb Ud),  Rt = E Rb E,
        Zt = (Td + Tu Rt)(Ud + Uu Rt)^-1,  E = diag(exp(-nuP h), exp(-nuS h)).
    ``max_step`` is accepted for compatibility and no longer used (versions up
    to 0.1.3 used 0.25 m sub-steps with growing exponentials). ``k`` must be
    real; complex k is rejected rather than silently projected."""
    profile = profile.at_frequency(w / (2*np.pi), damping)
    _require_real(k, "seabed_impedance")
    k = np.atleast_1d(np.asarray(k, float)).copy()
    # At very large k the two displacement columns become nearly parallel.
    # If the first interface is beyond 60 decay lengths, its reflected
    # contribution is negligible. Use T U^-1 directly for the top medium,
    # rationalizing k^2 - p*s to avoid subtracting two nearly equal numbers.
    top = profile.layers[0] if profile.layers else profile.halfspace
    vp, vs = _complex_speeds(top, damping)
    high = np.abs(k) > 100 * max(abs(w/vp), abs(w/vs))
    if profile.layers:
        high &= np.abs(k) * top.thickness > 61
    if np.any(high) and w != 0:
        h = k[high]
        a, b = (w/vp)**2, (w/vs)**2
        p, s = _vsqrt(h*h - a), _vsqrt(h*h - b)
        ratio = b * (h*h + p*s) / ((a+b)*h*h - a*b)
        mu = top.density * vs**2
        result = np.empty((k.size, 2, 2), complex)
        result[high, 0, 0] = -mu * p * ratio
        result[high, 1, 1] = -mu * s * ratio
        result[high, 0, 1] = 1j * mu * h * (2 - ratio)
        result[high, 1, 0] = -result[high, 0, 1]
        if not np.all(high):
            result[~high] = seabed_impedance(profile, k[~high], w, damping, max_step)
        return result
    for lay in profile.layers:
        # At k = w/Vp or w/Vs of a lossless finite layer the up- and down-going
        # basis vectors coalesce (a representation singularity; the response is
        # continuous there). Nudge such samples by 1 part in 1e9.
        for v in _complex_speeds(lay, damping):
            if np.imag(v) == 0.0:
                kc = w / np.real(v)
                near = np.abs(k - kc) <= 1e-10 * kc
                k[near] = kc * (1 + 1e-9)
    # Jiang et al. (2025), Eq. 5: outgoing P and SV columns give Z = T U^-1.
    # See METHODS.md for the displacement and traction convention.
    hs = profile.halfspace
    vp_h, vs_h = _complex_speeds(hs, damping)
    P, S, _, _ = _eigvectors(k, w, vp_h, vs_h, hs.density, -1)
    E = np.stack([P, S], -1)
    Z = np.linalg.solve(np.swapaxes(E[:, :2, :], 1, 2), np.swapaxes(E[:, 2:, :], 1, 2))
    Z = np.swapaxes(Z, 1, 2)                     # Z = T U^-1
    for lay in reversed(profile.layers):
        vp_l, vs_l = _complex_speeds(lay, damping)
        Ed, Eu, nup, nus = _wave_bases(k, w, vp_l, vs_l, lay.density)
        Ud, Td, Uu, Tu = Ed[:, :2, :], Ed[:, 2:, :], Eu[:, :2, :], Eu[:, 2:, :]
        # Reflection approach of Kennett and Kerry (1979). Match traction
        # and displacement at the base, then propagate down and up once
        # across the full thickness. Compare Jiang et al. (2025), Eq. 7,
        # which expresses the impedance update using a layer propagator.
        Rb = -np.linalg.solve(Tu - Z @ Uu, Td - Z @ Ud)
        e = np.stack([np.exp(-nup * lay.thickness), np.exp(-nus * lay.thickness)], -1)
        Rt = e[:, :, None] * Rb * e[:, None, :]
        Y = Ud + Uu @ Rt; Xt = Td + Tu @ Rt
        Z = np.swapaxes(np.linalg.solve(np.swapaxes(Y, 1, 2), np.swapaxes(Xt, 1, 2)), 1, 2)
    return Z


def vertical_green(profile: SeabedProfile, k: np.ndarray, w: float, damping: float = 0.0) -> np.ndarray:
    """Vertical seabed displacement per unit vertical seabed force, G_zz(k, w).
    ``k`` must be real (complex k is rejected, not projected)."""
    _require_real(k, "vertical_green")
    k = np.atleast_1d(np.asarray(k, float))
    Z = seabed_impedance(profile, k, w, damping).copy()
    if profile.water is not None:
        Z[:, 1, 1] += water_stiffness(profile, k, w)
    return -np.linalg.inv(Z)[:, 1, 1]


def water_stiffness(profile: SeabedProfile, k: np.ndarray, w: float) -> np.ndarray:
    """Seabed pressure per unit downward seabed displacement of the water
    column, rho_w w^2 tanh(nu H) / nu (even in nu, so branch-free), with the
    analytic limit rho_w w^2 H (1 - (nu H)^2 / 3) at the acoustic threshold
    k = w / c_w instead of 0/0."""
    _require_real(k, "water_stiffness")
    # SRipple's acoustic boundary condition. Pressure vanishes at the top,
    # so p(z) is proportional to sinh(nu*z) for depth from the water surface.
    # At the bed use dp/dz = rho_w*w^2*uz to obtain p/uz.
    wat = profile.water
    k = np.atleast_1d(np.asarray(k, float))
    nw = np.sqrt(k * k - (w / wat.sound_speed) ** 2 + 0j)
    x = nw * wat.depth
    small = np.abs(x) < 1e-4
    big = np.real(x) > 20.0                       # tanh -> 1 (avoids overflow in exp)
    th = np.tanh(np.where(small | big, 1.0, x))
    th = np.where(big, 1.0, th)
    ratio = np.where(small, wat.depth * (1 - x * x / 3), th / np.where(small, 1.0, nw))
    return wat.density * w * w * ratio


def static_compliance(profile: SeabedProfile, damping: float = 0.0, *, frequency_hz=None) -> complex:
    """Large-k limit A of k * G_zz(k): the static vertical compliance of the
    uppermost solid, A = 1 / [2 mu (1 - Vs^2 / Vp^2)] (complex with damping).
    The water stiffness decays as 1/k and does not contribute. For the causal
    law, frequency_hz must specify the positive temporal frequency in Hz:
    this is a large-spatial-wavenumber asymptote at that frequency, not the
    zero-frequency limit of the causal material law."""
    top = profile.layers[0] if profile.layers else profile.halfspace
    if profile.frequency_dependent:
        resolved=profile.at_frequency(frequency_hz,damping)
        top=resolved.layers[0] if resolved.layers else resolved.halfspace
    vp, vs = _complex_speeds(top, damping)
    mu = top.density * vs * vs
    return 1.0 / (2 * mu * (1 - vs * vs / (vp * vp)))


def _wavenumber_sum(profile, w, r, damping, A, k_max, dk, taper, max_samples=None):
    """Midpoint-rule remainder integral on [0, k_max] with step close to dk."""
    nk = max(int(np.ceil(k_max / dk)), 16)
    if max_samples is not None and nk > max_samples:
        raise RuntimeError(f"Wavenumber sample limit reached at {w/(2*np.pi):g} Hz. Increase max_samples (MAX_WAVENUMBER_SAMPLES in the notebook).")
    checkpoint()
    dk = k_max / nk
    k = (np.arange(nk) + 0.5) * dk
    win = np.ones(nk)
    nt = int(taper * nk)
    if nt > 0:
        win[-nt:] = 0.5 * (1 + np.cos(np.pi * np.arange(1, nt + 1) / nt))
    rem = (vertical_green(profile, k, w, damping) * k - A) * win
    return rem @ j0(np.outer(k, r)) * dk / (2 * np.pi) + A / (2 * np.pi * r), nk


class _NestedTrapezoid:
    """Trapezoid rule for int_a^{a + N h} F(k) dk on nested uniform grids
    k = a + j h, with F(k) = (G(k) k - A) J0(k r) (a vector over receivers).
    Doubling the length adds only the new interval; halving h adds only the
    new midpoints, T(h/2) = T(h)/2 + (h/2) sum F(new points). Every F value is
    computed once."""

    def __init__(self, profile, w, r, damping, A, a, h, n, chunk=20000):
        self.p, self.w, self.r, self.D, self.A, self.a, self.h, self.n, self.chunk = \
            profile, w, r, damping, A, a, h, n, chunk
        self.f0 = -A * np.ones(len(r), complex) if a == 0 else self._sum(np.array([a]))
        self.interior = self._sum(a + np.arange(1, n) * h)
        self.f_end = self._sum(np.array([a + n * h]))

    def _sum(self, k):
        s = np.zeros(len(self.r), complex)
        for b in range(0, len(k), self.chunk):
            checkpoint("synthetic_integral_chunk", samples=min(self.chunk, len(k)-b))
            kk = k[b:b + self.chunk]
            rem = vertical_green(self.p, kk, self.w, self.D) * kk - self.A
            s += rem @ j0(np.outer(kk, self.r))
        return s

    def value(self):
        return self.h * (0.5 * self.f0 + self.interior + 0.5 * self.f_end)

    @property
    def k_end(self):
        return self.a + self.n * self.h

    def double_range(self):
        n, h = self.n, self.h
        self.interior = self.interior + self.f_end + self._sum(self.a + np.arange(n + 1, 2 * n) * h)
        self.f_end = self._sum(np.array([self.a + 2 * n * h]))
        self.n = 2 * n

    def halve_step(self):
        h2 = self.h / 2
        self.interior = self.interior + self._sum(self.a + (2 * np.arange(self.n) + 1) * h2)
        self.h, self.n = h2, 2 * self.n


def _rel_change(new, old, history=None, stage=None, offsets=None, receiver_floor=1e-6):
    """Largest complex change over receivers, relative to each receiver's
    magnitude (floored by default at 1e-6 of the largest, so near-nodal receivers do not
    dominate)."""
    scale = np.maximum(np.abs(new), max(receiver_floor * np.abs(new).max(), np.finfo(float).tiny))
    relative = np.abs(new - old) / scale
    idx = int(np.argmax(relative))
    change = float(relative[idx])
    if history is not None:
        history.setdefault(stage, []).append({"observable": "uz", "index": idx,
            "relative_change": change, "offset_m": float(offsets[idx])})
    return change


def synthetic_vertical_records(profile: SeabedProfile, frequencies: np.ndarray, offsets: np.ndarray,
                               damping: Optional[float] = None, v_floor: Optional[float] = None,
                               n_k: Optional[int] = None, k_factor: float = 6.0,
                               taper: float = 0.3, rtol: float = 1e-4, max_refine: int = 10,
                               return_info: bool = False, max_samples: Optional[int] = None, *, receiver_floor: float = 1e-6):
    """Vertical seabed displacement spectra U(f, r) (m per N of force spectrum)
    for a vertical point force on the seabed, by direct wavenumber integration
    (no modal assumptions), including the near field.

    U(r) = 1/(2 pi) int_0^inf G_zz(k) J0(k r) k dk. The large-k term A/k of
    G_zz (``static_compliance``, from the uppermost material) is subtracted and
    its transform A/(2 pi r) added exactly. In a layered seabed G_zz reaches
    that limit only for k well above 1/(depth of the first contrast), so the
    remainder can be large at moderate k.

    Convergence (default, when neither ``v_floor`` nor ``n_k`` is given): the
    integral is split at the initial k_max, which lies beyond every surface-wave
    pole. On [0, k_max] the sample spacing is halved until the complex response
    at every receiver changes by less than ``rtol`` (this resolves narrow
    fluid-coupled poles whose width is not set by the solid damping). The
    smooth remainder beyond k_max is extended by range doubling until the same
    holds, and its spacing is then checked by halving. Both regions use the
    trapezoid rule on nested grids (each Green-function value is computed once)
    and no end taper, since the range itself is tested. A RuntimeWarning is issued if ``max_refine`` steps do not
    suffice.
    Explicit ``v_floor`` or ``n_k`` disables the corresponding refinement and
    reproduces the fixed-grid behaviour of version 0.1.1.

    Parameters
    ----------
    receiver_floor : fraction in (0, 1], default 1e-6
        Minimum convergence denominator as a fraction of the largest response.
        Increasing it relaxes accuracy checks on weak receivers.
    damping : explicitly supply missing material ratios or pass D > 0,
        otherwise synthesis raises ValueError. Scalar D supplies both loss ratios to every
        layer that has no dp/ds of its own. Per-material ``dp``/``ds`` on the
        profile override it. The smallest damping in the profile sets the
        initial pole-region spacing and must be > 0: with real-axis
        surface-wave poles the lossless integral needs the outgoing pole
        prescription (limiting absorption), which is not implemented.
    v_floor : if given, integrate to k = w / v_floor (no range refinement).
    n_k : if given, number of wavenumber samples (no spacing refinement).
    k_factor : initial range, max(k_factor w / min(Vs), 4 / min(offset)).
    taper : fraction of the k range tapered (cosine) at the upper end; used
        only on the fixed-grid path (explicit ``v_floor`` or ``n_k``).
    rtol : relative tolerance of the complex response at every receiver.
    max_samples : optional bound on total wavenumber intervals. The default
        None retains the established unlimited grid policy.
    return_info : also return a list of per-frequency dicts with the final
        k_max, number of samples, last relative changes, and convergence flags.

    Returns an array (n_freq, n_offsets), or (array, info) with ``return_info``.
    """
    import warnings
    if max_samples is not None and (isinstance(max_samples,(bool,np.bool_)) or
            not np.isfinite(max_samples) or int(max_samples)!=max_samples or max_samples<32):
        raise ValueError("max_samples must be an integer >= 32 or None")
    damping = checks_wave.synthesis_damping(profile, damping)
    receiver_floor = checks_wave.receiver_floor(receiver_floor)
    if int(max_refine) != max_refine or max_refine < 1:
        raise ValueError("max_refine must be an integer >= 1")
    if not (np.isfinite(rtol) and rtol > 0):
        raise ValueError("rtol must be positive and finite")
    d_min = profile.min_damping(damping)
    if not d_min > 0:
        raise ValueError("synthetic_vertical_records requires damping > 0 in every material (scalar "
                         "damping and any per-layer dp/ds); the lossless (D = 0) integral with "
                         "real-axis poles is not supported")
    f = np.atleast_1d(np.asarray(frequencies, float)); r = np.atleast_1d(np.asarray(offsets, float))
    if f.ndim != 1 or f.size == 0 or not np.all(np.isfinite(f)) or np.any(f <= 0):
        raise ValueError("frequencies must be a non-empty 1-D array of positive finite values")
    if r.ndim != 1 or r.size == 0 or not np.all(np.isfinite(r)) or np.any(r <= 0):
        raise ValueError("offsets must be a non-empty 1-D array of positive finite values")
    if profile.frequency_dependent:
        from copy import deepcopy
        output=[]; checks=[]; seen={}
        for fi in f:
            if fi in seen:
                j = seen[fi]
                output.append(output[j])
                checks.append(deepcopy(checks[j]))
                continue
            seen[fi] = len(output)
            values, info = synthetic_vertical_records(profile.at_frequency(fi, damping), [fi], r,
                damping=damping, v_floor=v_floor, n_k=n_k, k_factor=k_factor, taper=taper,
                rtol=rtol, max_refine=max_refine, max_samples=max_samples, return_info=True, receiver_floor=receiver_floor)
            output.append(values[0]); checks.append(info[0])
        output=np.asarray(output)
        return (output,checks) if return_info else output
    A = static_compliance(profile, damping)
    out = np.zeros((len(f), len(r)), complex)
    from copy import deepcopy
    info = []
    seen = {}
    for i, fi in enumerate(f):
        checkpoint("synthetic_frequency_started", frequency=float(fi), index=i, count=len(f))
        if fi in seen:
            j = seen[fi]
            out[i] = out[j]
            info.append(deepcopy(info[j]))
            continue
        seen[fi] = i
        w = 2 * np.pi * fi
        # Low loss makes the pole spacing fine. Do not extend that fine grid
        # into the smooth tail if even one required refinement would exceed
        # the budget. Keep user-specified grids and the convergence tests.
        near_limit = 4.0 / r.min()
        pole_limit = 6.0 * w / min(profile.vs_min, profile.water.sound_speed
                                    if profile.water is not None else profile.vs_min)
        over_budget = (k_factor == 6 and max_samples is not None and
                       near_limit > pole_limit and
                       2*near_limit > max_samples*(w/profile.vs_min)*d_min/10)
        if v_floor is None and n_k is None and (over_budget or near_limit > 60*w/profile.vs_min):
            from .synthetics import synthetic_sensor_records
            values,checks=synthetic_sensor_records(profile,[fi],r,components='uz',damping=damping,
                rtol=rtol,max_refine=max_refine,max_samples=np.iinfo(np.intp).max if max_samples is None else max_samples,
                return_info=True,strict=False,integration='split',receiver_floor=receiver_floor)
            out[i]=values['uz'][0];info.append(checks[0]);continue
        k_max = w / v_floor if v_floor is not None else max(k_factor * w / profile.vs_min, 4.0 / r.min())
        if n_k is None:
            dk = min(2 * np.pi / r.max() / 40.0, (w / profile.vs_min) * d_min / 10.0)
        else:
            dk = k_max / int(n_k)
        drivers = {}
        rec = {"receiver_floor": receiver_floor, "convergence_drivers": drivers, "frequency": fi, "range_converged": None, "step_converged": None, "range_change": np.nan, "step_change": np.nan}
        if v_floor is None and n_k is None:                     # adaptive, two regions (default)
            # [0, kA]: contains every surface-wave pole (kA >= k_factor w / min Vs); refine the spacing.
            # [kA, kB]: smooth decaying remainder; extend the range, then check its spacing.
            nA = max(int(np.ceil(k_max / dk)), 16)
            hB = min(2 * np.pi / r.max() / 40.0, k_max / 64.0)
            nB = max(int(np.ceil(k_max / hB)), 16)
            if max_samples is not None and nA+nB>max_samples:
                raise RuntimeError(f"Initial wavenumber grid exceeds max_samples at {fi:g} Hz. Increase MAX_WAVENUMBER_SAMPLES in the notebook.")
            QA = _NestedTrapezoid(profile, w, r, damping, A, 0.0, k_max / nA, nA)
            QB = _NestedTrapezoid(profile, w, r, damping, A, k_max, k_max / nB, nB)
            def full(QA=QA, QB=QB):
                return (QA.value() + QB.value()) / (2 * np.pi) + A / (2 * np.pi * r)
            U = full()                                          # convergence is judged on the full response
            rec["range_converged"] = rec["step_converged"] = False
            for _ in range(max_refine):                         # 1. spacing in the pole region
                if max_samples is not None and 2*QA.n+QB.n>max_samples:
                    raise RuntimeError(f"Wavenumber sample limit reached at {w/(2*np.pi):g} Hz. Increase max_samples (MAX_WAVENUMBER_SAMPLES in the notebook).")
                QA.halve_step(); U2 = full(); rec["step_change"] = _rel_change(U2, U, drivers, "pole_spacing", r, receiver_floor); U = U2
                if rec["step_change"] < rtol:
                    rec["step_converged"] = True; break
            for _ in range(max_refine):                         # 2. range of the remainder
                if max_samples is not None and QA.n+2*QB.n>max_samples:
                    raise RuntimeError(f"Wavenumber sample limit reached at {w/(2*np.pi):g} Hz. Increase max_samples (MAX_WAVENUMBER_SAMPLES in the notebook).")
                QB.double_range(); U2 = full(); rec["range_change"] = _rel_change(U2, U, drivers, "tail_range", r, receiver_floor); U = U2
                if rec["range_change"] < rtol:
                    rec["range_converged"] = True; break
            tail_ok = False
            for _ in range(max_refine):                         # 3. spacing of the remainder
                if max_samples is not None and QA.n+2*QB.n>max_samples:
                    raise RuntimeError(f"Wavenumber sample limit reached at {w/(2*np.pi):g} Hz. Increase max_samples (MAX_WAVENUMBER_SAMPLES in the notebook).")
                QB.halve_step(); U2 = full(); ch = _rel_change(U2, U, drivers, "tail_spacing", r, receiver_floor); U = U2
                if ch < rtol:
                    tail_ok = True; break
            rec["step_change"] = max(rec["step_change"], ch)
            rec["step_converged"] = rec["step_converged"] and tail_ok
            k_max, nk = QB.k_end, QA.n + QB.n
        else:                                                   # fixed grid in at least one control
            U, nk = _wavenumber_sum(profile, w, r, damping, A, k_max, dk, taper, max_samples=max_samples)
            if v_floor is None:
                rec["range_converged"] = False
                for _ in range(max_refine):
                    k_max *= 2
                    U2, nk = _wavenumber_sum(profile, w, r, damping, A, k_max, dk, taper, max_samples=max_samples)
                    rec["range_change"] = _rel_change(U2, U, drivers, "range", r, receiver_floor); U = U2
                    if rec["range_change"] < rtol:
                        rec["range_converged"] = True; break
            if n_k is None:
                rec["step_converged"] = False
                for _ in range(max_refine):
                    dk /= 2
                    U2, nk = _wavenumber_sum(profile, w, r, damping, A, k_max, dk, taper, max_samples=max_samples)
                    rec["step_change"] = _rel_change(U2, U, drivers, "spacing", r, receiver_floor); U = U2
                    if rec["step_change"] < rtol:
                        rec["step_converged"] = True; break
        for key in ("range_converged", "step_converged"):
            if rec[key] is False:
                warnings.warn(f"synthetic_vertical_records: {key.split('_')[0]} not converged to rtol={rtol:g} "
                              f"at {fi:g} Hz after {max_refine} refinements", RuntimeWarning, stacklevel=2)
        rec.update(k_max=k_max, n_k=nk)
        info.append(rec)
        out[i] = U
    return (out, info) if return_info else out


def hankel_amplitude(profile: SeabedProfile, frequency: float, velocity_guess: float,
                     rel_bracket: float = 1e-4) -> tuple[float, float]:
    """Refine an elastic pole of G_zz near ``velocity_guess`` and return
    (phase velocity, k * |residue|), the reference value for the thin-layer
    ``uz`` amplitude. Raises ValueError when no sign change of Re(1/G) is
    found, which happens for modes with vanishing seabed motion. Per-layer
    damping on the profile is ignored (the elastic pole is refined)."""
    from scipy.optimize import brentq

    profile = profile.elastic()
    w = 2 * np.pi * frequency
    g = lambda k: float(np.real(1.0 / vertical_green(profile, np.array([k]), w)[0]))
    k0 = w / velocity_guess
    kr = brentq(g, k0 * (1 - rel_bracket), k0 * (1 + rel_bracket), xtol=1e-14)
    dk = kr * 1e-7
    res = abs(1.0 / ((g(kr + dk) - g(kr - dk)) / (2 * dk)))
    return w / kr, kr * res


def ricker_spectrum(frequencies: np.ndarray, peak_frequency: float) -> np.ndarray:
    """Amplitude spectrum of a Ricker wavelet with the given peak frequency."""
    f = np.asarray(frequencies, float)
    return (2 / np.sqrt(np.pi)) * f**2 / peak_frequency**3 * np.exp(-(f / peak_frequency) ** 2)


def to_time_domain(spectra: np.ndarray, frequencies: np.ndarray, wavelet: Optional[np.ndarray] = None,
                   delay: float = 0.0, *, profile=None, nyquist="pad") -> tuple[np.ndarray, np.ndarray]:
    """Inverse Fourier transform of continuous spectra U(f, r) on f = df, 2 df,
    ..., f_max into real time series (n_t, n_offsets):

        u(t) = int U(f) S(f) exp(+2 pi i f delay) exp(-2 pi i f t) df

    over positive and negative frequencies (U(-f) = conj U(f)), with record
    length 1/df. The default appends a zero Nyquist bin, so the sample interval
    is 1/(2 (f_max + df)) and both quadratures of f_max survive. Set
    nyquist="legacy" to retain the old 1/(2 f_max) interval and real-only
    endpoint. Pass the original profile for a damping-law warning. Units follow U times S
    (e.g. m per N for displacement per unit force spectrum). ``wavelet`` S(f)
    may be complex and must use the package's exp(-i w t) convention; under
    it, a source delayed by tau has S(f) exp(+2 pi i f tau). ``delay`` applies
    such a delay. The f = 0 term is taken as zero; choose df small enough for
    the slowest arrival at the farthest offset (the result is periodic in 1/df).
    """
    f = np.asarray(frequencies, float)
    if (f.ndim != 1 or not f.size or not np.isfinite(f).all() or f[0] <= 0
            or not np.allclose(np.diff(f), f[0], rtol=1e-6, atol=0.0)):
        raise ValueError("frequencies must be df, 2 df, ..., f_max (uniform, starting at positive df)")
    if nyquist not in ("pad", "legacy"):
        raise ValueError("nyquist must be 'pad' or 'legacy'")
    U = np.asarray(spectra, complex)
    if U.ndim == 1:
        U = U[:, None]
    if U.ndim != 2 or U.shape[0] != f.size or not U.shape[1] or not np.isfinite(U).all():
        raise ValueError("spectra must be finite with shape (frequency, receiver) or (frequency,)")
    S = np.ones_like(f, dtype=complex) if wavelet is None else np.asarray(wavelet, complex)
    if S.shape != f.shape or not np.isfinite(S).all():
        raise ValueError("wavelet must have one finite complex value per frequency")
    if not np.isscalar(delay) or not np.isrealobj(delay) or not np.isfinite(delay):
        raise ValueError("delay must be finite and real")
    checks_wave.warn_time_law(profile)
    df = f[0]
    Y = U * (S * np.exp(2j * np.pi * f * delay))[:, None]
    nt = 2 * (len(f) + int(nyquist == "pad"))
    X = np.zeros((nt // 2 + 1, U.shape[1]), complex)
    X[1:len(f)+1] = np.conj(Y)  # NumPy uses exp(+i w t)
    x = np.fft.irfft(X, n=nt, axis=0) * (nt * df)
    t = np.arange(nt) / (nt * df)
    return t, x
