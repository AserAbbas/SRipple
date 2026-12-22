# SPDX-License-Identifier: GPL-3.0-or-later
"""Adaptive surface point-force records for vertical, inline and transverse forces.

Axisymmetric surface response: uz uses J0, outward radial ux uses i*Gxz*J1,
and inline strain is d(ux)/dr using k*J1'. Analytic static near-field terms
are removed and added back. Pressure uses the exact water stiffness and a
regularized 1/k tail with its Struve/Bessel transform. Temporal derivatives
and source weighting are applied after these mechanical Green responses.

Zero depth is the top of the solid. Nonzero depths use depth.py.
"""

from __future__ import annotations

import warnings
from copy import deepcopy

import numpy as np
from scipy.special import j0, j1, k0, k1, struve, y0

from . import _waveform_checks as checks_wave
from . import exact as ex
from .control import _solve_frequency, checkpoint, controlled
from .profile import _boolean, complex_speeds


class SyntheticConvergenceError(RuntimeError):
    def __init__(self, message, info=None):
        super().__init__(message)
        self.info = info


def _halfspace_impedance(material, k, w, damping):
    """Rationalized half-space impedance, avoiding nuP*nuS-k^2 cancellation."""
    vp, vs = complex_speeds(material, damping)
    rho = material.density
    mu = rho * vs * vs
    aa = (w / vp) ** 2
    bb = (w / vs) ** 2
    p = ex._vsqrt(k * k - aa)
    s = ex._vsqrt(k * k - bb)
    product = p * s
    denominator = product + k * k
    difference = product - k * k
    safe = np.abs(denominator) > 1e-4 * np.maximum(np.maximum(np.abs(product), k * k), 1e-300)
    difference[safe] = (-(k[safe] ** 2) * (aa + bb) + aa * bb) / denominator[safe]
    Z = np.empty((len(k), 2, 2), complex)
    Z[:, 0, 0] = rho * w * w * p / difference
    Z[:, 1, 1] = rho * w * w * s / difference
    cross = 1j * k * (2 * mu + rho * w * w / difference)
    Z[:, 0, 1] = cross
    Z[:, 1, 0] = -cross
    return Z


def _impedance(profile, k, w, damping):
    k = np.atleast_1d(np.asarray(k, float)).copy()
    critical = ex._critical_mask(profile.layers, k, w, damping)
    if critical.any():
        result = np.empty((len(k), 2, 2), complex)
        result[critical] = ex._critical_impedance(profile, k[critical], w, damping)
        if not critical.all():
            result[~critical] = _impedance(profile, k[~critical], w, damping)
        return result
    if profile.layers:
        # The round-trip reflection beyond 60 decay lengths is negligible.
        top = profile.layers[0]
        vp, vs = complex_speeds(top, damping)
        deep = (k * top.thickness > 61) & (k > 16 * max(abs(w / vp), abs(w / vs)))
        if np.any(deep):
            result = np.empty((len(k), 2, 2), complex)
            result[deep] = _halfspace_impedance(top, k[deep], w, damping)
            if not np.all(deep):
                result[~deep] = _impedance(profile, k[~deep], w, damping)
            return result
    # Jiang et al. (2025), Eq. 5: outgoing half-space impedance T U^-1.
    # Here the closed form avoids cancellation at large horizontal k.
    Z = _halfspace_impedance(profile.halfspace, k, w, damping)
    for layer in reversed(profile.layers):
        vp, vs = complex_speeds(layer, damping)
        Ed, Eu, p, s = ex._wave_bases(k, w, vp, vs, layer.density)
        Ud, Uu, Tu = Ed[:, :2], Eu[:, :2], Eu[:, 2:]
        local = _halfspace_impedance(layer, k, w, damping)
        # Reflection formulation (Kennett and Kerry, 1979). With Td = local @ Ud,
        # the following update is the one in exact.seabed_impedance written
        # as a correction to the local impedance. See METHODS.md for the
        # relation to the propagator recursion in Jiang et al. (2025), Eq. 7.
        decay = np.column_stack((np.exp(-p * layer.thickness), np.exp(-s * layer.thickness)))
        change = ex._layer_coordinates(
            k, w, vp, vs, layer.density, layer.thickness, Ed, Eu, p, s, decay
        )
        R = -np.linalg.solve(Tu - Z @ Uu, (local - Z) @ Ud)
        Rt = ex._round_trip(R, decay, change)
        Y = Ud + Uu @ Rt
        correction = (Tu - local @ Uu) @ Rt
        Z = local + np.swapaxes(
            np.linalg.solve(np.swapaxes(Y, 1, 2), np.swapaxes(correction, 1, 2)), 1, 2
        )
    return Z


def _surface_response(profile, k, w, damping):
    k = np.atleast_1d(np.asarray(k, float))
    Z = _impedance(profile, k, w, damping)
    stiffness = np.zeros(len(k), complex)
    if profile.water is not None:
        stiffness = ex.water_stiffness(profile, k, w)
        Z[:, 1, 1] += stiffness
    force = np.zeros((len(k), 2), complex)
    force[:, 1] = -1.0
    displacement = np.linalg.solve(Z, force[..., None])[..., 0]
    return displacement[:, 0], displacement[:, 1], stiffness * displacement[:, 1]


def _pressure_transform(z):
    """Integral J0(u)/(u+z) du; stable large-z form of pi/2*(H0-Y0)."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    large = z > 40
    out[~large] = np.pi / 2 * (struve(0, z[~large]) - y0(z[~large]))
    inverse = 1 / z[large] ** 2
    out[large] = (
        1
        + inverse
        * (
            -1
            + inverse
            * (9 + inverse * (-225 + inverse * (11025 + inverse * (-893025 + inverse * 108056025))))
        )
    ) / z[large]
    return out


class _Kernel:
    def __init__(self, profile, w, r, components, damping):
        self.profile, self.w, self.r, self.components, self.damping = (
            profile,
            w,
            r,
            components,
            damping,
        )
        top = profile.layers[0] if profile.layers else profile.halfspace
        vp, vs = complex_speeds(top, damping)
        mu = top.density * vs * vs
        ratio = (vs / vp) ** 2
        self.Az = 1 / (2 * mu * (1 - ratio))
        self.Ar = -ratio * self.Az
        self.a = max(1 / r.min(), w / profile.vs_min)
        self.Cp = 0.0 if profile.water is None else profile.water.density * w * w * self.Az
        # Next homogeneous high-k term; water adds the rank-one loading correction.
        self.Cr = (
            -((w / vs) ** 2) / (8 * mu) * (1 + 2 * ratio / (1 - ratio) ** 2) + self.Ar * self.Cp
        )
        z = self.a * r
        radial_tail = (1 / z - k1(z)) / self.a
        strain_tail = -1 / z**2 + k0(z) + k1(z) / z
        self.chunk = max(32, min(20000, 4000000 // len(r)))
        self.static = np.empty((len(components), len(r)), complex)
        for i, component in enumerate(components):
            if component == "uz":
                self.static[i] = self.Az / (2 * np.pi * r)
            elif component == "ux":
                self.static[i] = self.Ar / (2 * np.pi * r) + self.Cr / (2 * np.pi) * radial_tail
            elif component == "exx":
                self.static[i] = (
                    -self.Ar / (2 * np.pi * r * r) + self.Cr / (2 * np.pi) * strain_tail
                )
            else:
                self.static[i] = self.Cp / (2 * np.pi) * _pressure_transform(self.a * r)

    def sum(self, k):
        k = np.asarray(k, float)
        total = np.zeros((len(self.components), len(self.r)), complex)
        need0 = any(c in self.components for c in ("uz", "exx", "p"))
        need1 = any(c in self.components for c in ("ux", "exx"))
        for start in range(0, len(k), self.chunk):
            checkpoint(
                "wavenumber_chunk",
                frequency=self.w / (2 * np.pi),
                samples=min(self.chunk, len(k) - start),
            )
            q = k[start : start + self.chunk]
            gx, gz, gp = _surface_response(self.profile, q, self.w, self.damping)
            x = np.outer(q, self.r)
            # Fourier-Bessel synthesis: Kennett (1980). For the vertical
            # point-force transform see Wu et al. (2025), Eq. 1 (METHODS.md).
            # SRipple integrates over positive real k, with J0 for vertical and
            # J1 for radial motion. dJ1(x)/dx = J0(x)-J1(x)/x gives strain.
            B0 = j0(x) if need0 else None
            B1 = j1(x) if need1 else None
            for i, component in enumerate(self.components):
                if component == "uz":
                    values = (gz * q - self.Az)[:, None] * B0
                elif component == "ux":
                    values = (1j * gx * q - self.Ar - self.Cr / (q * q + self.a * self.a))[
                        :, None
                    ] * B1
                elif component == "exx":
                    ratio = np.empty_like(x)
                    small = abs(x) < 1e-5
                    ratio[small] = 0.5 - x[small] ** 2 / 16 + x[small] ** 4 / 384
                    np.divide(B1, x, out=ratio, where=~small)
                    values = ((1j * gx * q - self.Ar - self.Cr / (q * q + self.a * self.a)) * q)[
                        :, None
                    ] * (B0 - ratio)
                else:
                    values = (gp * q - self.Cp / (q + self.a))[:, None] * B0
                total[i] += values.sum(axis=0)
        if not np.isfinite(total).all():
            raise SyntheticConvergenceError("Non-finite sensor integral")
        return total


class _TransverseKernel:
    """Gyy for a physical horizontal point force perpendicular to the x line.

    Angular projection gives longitudinal P-SV weight J1(x)/x and SH weight
    J0(x)-J1(x)/x. Keeping both is essential for the finite-distance Green
    tensor. The transverse Cerruti term and the full top homogeneous SH projection
    are restored analytically, leaving an exponentially decaying SH tail.
    """

    def __init__(self, profile, w, r, components, damping):
        from .love import _reflected_sh_green

        self.sh_reflection = _reflected_sh_green
        self.profile, self.w, self.r, self.damping = profile, w, r, damping
        top = profile.layers[0] if profile.layers else profile.halfspace
        vp, vs = complex_speeds(top, damping)
        mu = top.density * vs * vs
        self.AL = 1 / (2 * mu * (1 - (vs / vp) ** 2))
        self.AH = 1 / mu
        self.chunk = max(32, min(20000, 4000000 // len(r)))
        x = 1j * (w / vs) * r
        correction = np.exp(x) - np.expm1(x) / x
        small = abs(x) < 1e-3
        correction[small] = x[small] * (
            0.5 + x[small] * (1 / 3 + x[small] * (1 / 8 + x[small] * (1 / 30 + x[small] / 144)))
        )
        # Exact homogeneous SH angular projection (Sommerfeld transform).
        # Subtracting this entire reference removes the algebraic SH tail.
        self.static = ((self.AL + correction / mu) / (2 * np.pi * r))[None, :]

    def sum(self, k):
        total = np.zeros((1, len(self.r)), complex)
        for start in range(0, len(k), self.chunk):
            checkpoint(
                "wavenumber_chunk",
                frequency=self.w / (2 * np.pi),
                samples=min(self.chunk, len(k) - start),
            )
            q = k[start : start + self.chunk]
            Z = _impedance(self.profile, q, self.w, self.damping)
            if self.profile.water is not None:
                Z[:, 1, 1] += ex.water_stiffness(self.profile, q, self.w)
            force = np.zeros((len(q), 2, 1), complex)
            force[:, 0, 0] = -1.0
            longitudinal = np.linalg.solve(Z, force)[:, 0, 0]
            shear = self.sh_reflection(self.profile, q, self.w, self.damping)
            x = np.outer(q, self.r)
            ratio = np.empty_like(x)
            small = abs(x) < 1e-5
            ratio[small] = 0.5 - x[small] ** 2 / 16 + x[small] ** 4 / 384
            np.divide(j1(x), x, out=ratio, where=~small)
            total[0] += (
                ((longitudinal * q - self.AL)[:, None] * ratio)
                + ((shear * q)[:, None] * (j0(x) - ratio))
            ).sum(axis=0)
        if not np.isfinite(total).all():
            raise SyntheticConvergenceError("Non-finite transverse point-force integral")
        return total


class _RadialKernel:
    """Full inline +x point force on the x axis, evaluated on its positive side.

    The P-SV and SH angular projectors are cos^2 and sin^2. Their transforms
    are J0-J1/x and J1/x respectively. See DLMF 10.6 and 10.9, and METHODS.md.
    Cross components have the opposite sign to a vertical force by reciprocity.
    """

    def __init__(self, profile, w, r, components, damping):
        from .love import _reflected_sh_green

        self.profile, self.w, self.r, self.components = profile, w, r, components
        self.damping, self.sh_reflection = damping, _reflected_sh_green
        self.horizontal = "ux" in components or "exx" in components
        self.chunk = max(32, min(20000, 1500000 // len(r)))
        # Reuse the vertical force's cross-term subtraction (G_zx = -G_xz).
        cross = _Kernel(profile, w, r, ("ux",), damping)
        self.a, self.Ar, self.Cr, self.AL = cross.a, cross.Ar, cross.Cr, cross.Az
        top = profile.layers[0] if profile.layers else profile.halfspace
        vp, vs = complex_speeds(top, damping)
        mu = top.density * vs**2
        b = (w / vs) ** 2
        gap = b - (w / vp) ** 2
        load = profile.water.density * w * w if profile.water else 0.0
        self.Cp = -load * self.Ar
        # k G_LL = AL + CL/k^2 + O(k^-4). The static longitudinal projector
        # integrates to zero off the source. Remove the next term for strain.
        self.CL = self.AL * ((b * b + 0.5 * gap**2) / (2 * gap) - 0.5 * b) + load * self.Ar**2
        z = self.a * r
        decay = np.exp(-z)
        t = (1 - (1 + z) * decay) / z**2
        L = (decay - t) / self.a
        dL = -decay - (decay - 2 * t) / z
        # Homogeneous SH part under J1(x)/x. The reflected SH kernel decays.
        x = 1j * (w / vs) * r
        h = np.expm1(x) / x
        self.static = np.empty((len(components), len(r)), complex)
        for i, c in enumerate(components):
            if c == "uz":
                self.static[i] = -cross.static[0]
            elif c == "p":
                self.static[i] = self.Cp * decay / (2 * np.pi)
            elif c == "ux":
                self.static[i] = (h / (mu * r) + self.CL * L) / (2 * np.pi)
            else:
                self.static[i] = ((np.exp(x) - 2 * h) / (mu * r * r) + self.CL * dL) / (2 * np.pi)

    def sum(self, k):
        total = np.zeros_like(self.static)
        for start in range(0, len(k), self.chunk):
            q = k[start : start + self.chunk]
            checkpoint("wavenumber_chunk", frequency=self.w / (2 * np.pi), samples=len(q))
            Z = _impedance(self.profile, q, self.w, self.damping)
            if self.profile.water:
                stiffness = ex.water_stiffness(self.profile, q, self.w)
                Z[:, 1, 1] += stiffness
            force = np.zeros((len(q), 2, 1), complex)
            force[:, 0, 0] = -1.0
            g = np.linalg.solve(Z, force)[..., 0]
            x = np.outer(q, self.r)
            B1 = j1(x)
            denom = q * q + self.a * self.a
            if self.horizontal:
                B0 = j0(x)
                small = x < 1e-3
                H = np.empty_like(x)
                np.divide(B1, x, out=H, where=~small)
                xs = x[small]
                H[small] = 0.5 - xs**2 / 16 + xs**4 / 384
                longitudinal = q * g[:, 0] - self.AL - self.CL * q / denom**1.5
                shear = q * self.sh_reflection(self.profile, q, self.w, self.damping)
                if "exx" in self.components:
                    dH = np.empty_like(x)
                    np.divide(B0 - 2 * H, x, out=dH, where=~small)
                    dH[small] = -xs / 8 + xs**3 / 96 - xs**5 / 3072
            for i, c in enumerate(self.components):
                if c == "ux":
                    values = longitudinal[:, None] * (B0 - H) + shear[:, None] * H
                elif c == "exx":
                    values = (q * longitudinal)[:, None] * (-B1 - dH) + (q * shear)[:, None] * dH
                elif c == "uz":
                    values = (1j * q * g[:, 1] + self.Ar + self.Cr / denom)[:, None] * B1
                else:
                    values = (1j * q * g[:, 1] * stiffness - self.Cp * q * q / denom**1.5)[
                        :, None
                    ] * B1
                total[i] += values.sum(axis=0)
        if not np.isfinite(total).all():
            raise SyntheticConvergenceError("Non-finite inline force integral")
        return total


class _Trapezoid:
    def __init__(self, kernel, a, h, n):
        self.kernel, self.a, self.h, self.n = kernel, a, h, int(n)
        self.first = kernel.sum(np.array([a]))
        self.last = kernel.sum(np.array([a + n * h]))
        self.interior = kernel.sum(a + np.arange(1, n) * h)

    def value(self):
        return self.h * (0.5 * self.first + self.interior + 0.5 * self.last)

    def halve_step(self):
        self.interior += self.kernel.sum(self.a + (np.arange(self.n) + 0.5) * self.h)
        self.n *= 2
        self.h /= 2

    @property
    def end(self):
        return self.a + self.h * self.n


class _Tail:
    """Geometric tail panels; each panel has independent nested trapezoid nodes.

    Relative panel spacing resolves layer-decay scales; a separate Bessel
    spacing resolves receiver oscillations. Neither inherits the tiny pole
    spacing over the whole near-field range.
    """

    def __init__(self, kernel, start, target, oscillation_step, budget):
        self.kernel, self.oscillation_step = kernel, oscillation_step
        self.panels = []
        self.level = 0
        self.initial = []
        a = start
        used = 0
        while a < target:
            width = a
            n = max(64, int(np.ceil(width / oscillation_step)))
            used += n
            if used > budget:
                raise SyntheticConvergenceError("Initial tail grid exceeds max_samples")
            self.initial.append((a, width, n))
            a *= 2
        for a, width, n in self.initial:
            self.panels.append(_Trapezoid(kernel, a, width / n, n))

    @property
    def n(self):
        return sum(p.n for p in self.panels)

    @property
    def end(self):
        return self.panels[-1].end

    def value(self):
        return sum((p.value() for p in self.panels), np.zeros_like(self.kernel.static))

    def _new_n(self):
        return max(
            64 * 2**self.level, int(np.ceil(self.end / self.oscillation_step * 2**self.level))
        )

    def growth(self, operation):
        return self.n if operation == "halve_step" else self._new_n()

    def double_range(self):
        start = self.end
        n = self._new_n()
        self.panels.append(_Trapezoid(self.kernel, start, start / n, n))

    def halve_step(self):
        for panel in self.panels:
            panel.halve_step()
        self.level += 1


def _observe(values, components, frequency, observables):
    # Isolate in-place transforms from the spectrum returned to the caller.
    data = {
        c: values[i] if observables is None else values[i].copy() for i, c in enumerate(components)
    }
    mapped = data if observables is None else observables(data, frequency)
    if not isinstance(mapped, dict) or not mapped:
        raise ValueError("observables must return a nonempty dictionary")
    checked = {}
    for key, value in mapped.items():
        a = np.asarray(value, complex)
        if a.ndim != 1 or not a.size or not np.isfinite(a).all():
            raise ValueError("Every observable must be a nonempty finite 1D array")
        if str(key) in checked:
            raise ValueError("Observable names must remain distinct when converted to strings")
        # A callback may reuse the same output buffer at the next refinement.
        checked[str(key)] = a if observables is None else a.copy()
    return checked


def _changes(new, old, history, stage, offsets, receiver_floor=1e-6):
    if set(new) != set(old):
        raise ValueError("Observable keys changed during integration")
    out = {}
    indices = {}
    for key, a in new.items():
        if a.shape != old[key].shape:
            raise ValueError("Observable shapes changed during integration")
        floor = max(receiver_floor * float(np.max(abs(a))), np.finfo(float).tiny)
        relative = abs(a - old[key]) / np.maximum(abs(a), floor)
        index = int(np.argmax(relative))
        indices[key] = index
        out[key] = float(relative[index])
    key = max(out, key=out.get)
    index = indices[key]
    history.setdefault(stage, []).append(
        {
            "observable": key,
            "index": index,
            "relative_change": out[key],
            "offset_m": None if offsets is None else float(offsets[index]),
        }
    )
    return out


def _surface_offsets(source_direction, r, depth_run):
    """Use positive surface radii while preserving the sign of an inline force."""
    side = None
    if not depth_run:
        if source_direction == "radial":
            if np.any(r == 0):
                raise ValueError(
                    "Radial source offsets must be nonzero. Move receivers away from the force."
                )
            side = np.sign(r)
            r = np.abs(r)
        if r.ndim != 1 or not len(r) or not np.isfinite(r).all() or np.any(r <= 0):
            raise ValueError("offsets must be positive and finite")
    return r, side


def _sensor_limits(profile, damping, receiver_floor, rtol, max_refine, max_samples):
    """Validate damping and positive integration limits."""
    damping = checks_wave.synthesis_damping(profile, damping)
    receiver_floor = checks_wave.receiver_floor(receiver_floor)
    checks_wave.check_rtol(rtol)
    checks_wave.integer_limit(max_refine, "max_refine", 1)
    checks_wave.integer_limit(max_samples, "max_samples", 32)
    return damping, receiver_floor


def _check_sensor_request(source_direction, components, profile, integration, observables):
    """Check component compatibility before either solver is started."""
    allowed = ("uz", "ux", "exx", "p") if source_direction != "transverse" else ("ut",)
    if not components or any(c not in allowed for c in components):
        raise ValueError(
            "Source " + source_direction + " supports components " + ", ".join(allowed)
        )
    if "p" in components and profile.water is None:
        raise ValueError("Pressure receivers require a water layer")
    if integration not in ("auto", "split", "contour"):
        raise ValueError("integration must be auto, split or contour")
    if observables is not None and not callable(observables):
        raise TypeError("observables must be callable or None")


def _surface_quadrature(frequency, profile, damping, source_direction, r, components, max_samples):
    """Construct separate grids for the pole region and decaying tail."""
    w = 2 * np.pi * frequency
    resolved = profile.at_frequency(frequency, damping)
    kernel = {"vertical": _Kernel, "radial": _RadialKernel, "transverse": _TransverseKernel}[
        source_direction
    ](resolved, w, r, components, damping)
    minimum_speed = min(
        resolved.vs_min,
        resolved.water.sound_speed if resolved.water is not None else resolved.vs_min,
    )
    kmax = 6 * w / minimum_speed
    oscillation_step = 2 * np.pi / r.max() / 40
    dk = min(oscillation_step, (w / minimum_speed) * resolved.min_damping(damping) / 10)
    if not np.isfinite(kmax) or not np.isfinite(dk) or dk <= 0 or kmax <= 0:
        raise ValueError("Frequency/geometry exceeds floating-point integration range")
    na = max(16, int(np.ceil(kmax / dk)))
    if na >= max_samples:
        raise SyntheticConvergenceError("Initial pole grid exceeds max_samples")
    A = _Trapezoid(kernel, 0.0, kmax / na, na)
    B = _Tail(kernel, kmax, max(2 * kmax, 4 / r.min()), oscillation_step, max_samples - na)
    return kernel, kmax, A, B


def _vertical_response(
    profile, frequency, r, damping, rtol, max_refine, max_samples, receiver_floor, strict
):
    """Verify both convergence checks for the default surface integrator."""
    # Preserve the established default path and its numerical results exactly.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data, info = _solve_frequency(
            ex.synthetic_vertical_records,
            profile,
            [frequency],
            r,
            damping=damping,
            rtol=rtol,
            max_refine=max_refine,
            return_info=True,
            max_samples=max_samples,
            receiver_floor=receiver_floor,
        )
    record = dict(info[0])
    record["components"] = ["uz"]
    record.update(checks_wave.convergence_scope(None, ["uz"]))
    record.setdefault("method", "existing vertical integrator")
    if strict and (not record["range_converged"] or not record["step_converged"] or caught):
        raise SyntheticConvergenceError(
            f"Vertical response not verified at {frequency:g} Hz", record
        )
    # catch_warnings above also intercepts warnings from nested integrations.
    # Preserve category and message when the caller opts into partial results.
    if not strict:
        for issue in caught:
            warnings.warn(issue.message, stacklevel=3)
        if not caught and not (record["range_converged"] and record["step_converged"]):
            warnings.warn(
                f"Vertical response not verified at {frequency:g} Hz",
                RuntimeWarning,
                stacklevel=3,
            )
    return data, record


def _sensor_coordinates(frequencies, offsets, source_direction):
    """Validate frequency sampling and source direction before depth dispatch."""
    f = np.atleast_1d(checks_wave.real_coordinates(frequencies, "frequencies"))
    r = np.atleast_1d(checks_wave.real_coordinates(offsets, "offsets"))
    if f.ndim != 1 or not len(f) or not np.isfinite(f).all() or np.any(f <= 0):
        raise ValueError("frequencies must be positive and finite")
    if not isinstance(source_direction, str) or source_direction not in (
        "vertical",
        "radial",
        "transverse",
        "monopole",
    ):
        raise ValueError(
            "source_direction must be vertical, radial (+x), transverse (+y), or water monopole"
        )
    return f, r


def _surface_contour(profile, frequency, r, damping, max_samples):
    """Estimate work after resolving frequency-dependent material properties."""
    loss = profile.min_damping(damping)
    w = 2 * np.pi * frequency
    return ex._prefer_contour(profile, w, r.min(), loss, max_samples, r.max())


def _vertical_grid(source_direction, components, observables, integration, frequency, r, profile):
    """Use the specialized vertical grid for ordinary surface geometry."""
    return (
        source_direction == "vertical"
        and components == ("uz",)
        and observables is None
        and integration == "auto"
        and 4 / r.min() <= 60 * (2 * np.pi * frequency / profile.vs_min)
    )


def _store_frequency(result, data, index):
    """Copy a single-frequency solve into the user-requested order."""
    for component, values in result.items():
        values[index] = data[component][0]


def _requested_geometry(profile, offsets, source_depth_m, receiver_depth_m, direction, components):
    """Return validated buried geometry or None for surface positions."""
    if (
        type(source_depth_m) in (int, float)
        and type(receiver_depth_m) in (int, float)
        and source_depth_m == receiver_depth_m == 0
        and direction != "monopole"
    ):
        return None
    from .depth import positions

    signed, zs, z = positions(
        profile, offsets, source_depth_m, receiver_depth_m, direction, components
    )
    return (signed, zs, z) if zs != 0 or np.any(z != 0) else None


@controlled
def synthetic_sensor_records(
    profile,
    frequencies,
    offsets,
    *,
    components=("uz",),
    damping=None,
    source_direction="vertical",
    source_depth_m=0.0,
    receiver_depth_m=0.0,
    rtol=1e-4,
    max_refine=10,
    max_samples=2000000,
    observables=None,
    return_info=False,
    strict=True,
    control=None,
    integration="auto",
    receiver_floor=1e-6,
):
    """Calculate frequency responses at surface, buried or submerged instruments.

    Parameters
    ----------
    profile : SeabedProfile
        Isotropic layered solids, with optional inviscid water; depth z is
        positive downward from the seabed/free surface.
    frequencies : array_like, shape (nf,)
        Positive finite frequencies f in Hz. Omega=2*pi*f is angular frequency
        in rad/s. Input order and repeated frequencies are preserved.
    offsets : array_like, shape (nr,)
        Horizontal distances in m (signed x for a radial force). Zero is allowed
        at a different depth. On the axis the radial reading uses the +x limit.
    source_depth_m, receiver_depth_m : metres
        One source depth and a common receiver depth or one per offset.
        Positive downward from the ground/seabed. Negative in open water.
        For suspended receivers use components=("p",). See DEPTH.md.
    components : str or sequence of str, optional
        Default: ('uz',).
        Vertical or radial force: uz/ux (vertical/outward-radial displacement, m/N), exx
        (inline strain, 1/N), p (water pressure, Pa/N). Transverse source: ut
        only (+y displacement, m/N).
    damping : float, optional
        Default: None. Provide a value if any solid lacks ratios.
        Nonnegative dimensionless fallback D for materials without explicit
        dp/ds. Per-material P/S ratios override it. Modal solvers default to 0;
        synthesis requires explicit ratios or a scalar for unspecified solids.
        Use zero for elastic material.
    source_direction : {'vertical', 'radial', 'transverse', 'monopole'}, optional
        Default: 'vertical'.
        Radial means fixed +x along the array. Transverse is a horizontal +y force with receivers on the x line. The
        full transverse response includes SH and P-SV angular projections.
        In water, vertical and radial forces are acoustic dipoles in N.
        A water monopole is normalized by volume flow (m^3/s) instead of N.
    receiver_floor : float, optional
        Minimum denominator as a fraction of the largest response for each
        observable. Default 1e-6. Larger values relax checks at weak receivers.
    rtol : float, optional
        Default: 0.0001.
        Positive relative tolerance for per-component or supplied-observable
        range/spacing checks. Smaller values cost more integration work.
    max_refine : int, optional
        Default: 10.
        Positive maximum refinements for each integration stage.
    max_samples : int, optional
        Default: 2000000.
        Maximum integration intervals per frequency, >=32. A resource-limit
        failure is explicit.
    observables : callable or None, optional
        Default: None.
        Optional observables(component_arrays, frequency_hz) returning a dict of
        derived arrays. Only callback outputs receive convergence tests
        when supplied. To check the returned fields too, include them in
        the mapping, e.g. return {**data, "gauge": np.diff(data["ux"])/2}
        for receivers spaced 2 m apart. This is useful for
        cancellation-sensitive finite gauges. The callback receives private
        copies. Results are copied before the next call, so reusable output
        buffers are safe. Keep keys and shapes consistent across refinements.
    return_info : bool, optional
        Default: False.
        True returns integration diagnostics with the response mapping.
        convergence_scope and checked_observables identify which outputs
        were checked. Only these quantities drive the stopping decision.
        convergence_drivers records the largest relative change at every
        refinement, with observable, zero-based index and offset in metres.
        Custom observables report their own indices and offset_m=None.
    strict : bool, optional
        Default: True.
        True raises on unresolved numerical failures; False returns explicit
        warnings for unresolved integrals. Set return_info=True to inspect the
        range and spacing checks. A returned partial result is not a passed
        accuracy check.
    control : RunControl or None, optional
        Default: None.
        Optional progress, cancellation and cooperative time limit; None adds no
        external control.
    integration : {'auto', 'split', 'contour'}, optional
        Default: 'auto'.
        auto estimates the real-grid cost at each frequency and switches to
        an outgoing contour for very low loss or costly close offsets.
        split requests separate pole and tail grids. contour explicitly uses
        the outgoing contour. Any zero damping or nonzero depth requires it.

    Returns
    -------
    dict or tuple
        Mapping component to complex array (nf,nr), or (mapping, diagnostics) when return_info=True. No source waveform is applied.

    Notes
    -----
    For the default surface geometry and source_direction='radial',
    a single horizontal force acts along +x. Supply offsets x_receiver-x_source
    on either side, excluding zero. ux denotes outward radial motion, so ux,
    uz, exx and pressure reverse sign across the source. An x-directed
    instrument instead reads sign(offset)*ux.

    source_direction='transverse' selects a horizontal force in +y with
    receivers on the x line; only ut (displacement in +y, m/N) is supported
    in that geometry. Its Green tensor contains SH and P-SV projections.
    Vertical, radial and pressure responses on that line are zero by symmetry.
    The default vertical source and its established results are retained.

    Returns {component: array(n_frequency,n_offset)}. uz/ux are vertical and
    outward-radial displacement (m/N), exx is radial inline strain (1/N), and
    p is acoustic pressure at the seabed or in the water (Pa/N for a point
    force). Suspended receivers measure only p. Frequency derivatives are
    inexpensive postprocessing, not new integrations. No source is applied.

    By default, refinements check each component independently. An
    optional observables(data,frequency) mapping replaces these checks and lets finite-gauge differences
    be checked directly, avoiding reliance on endpoint convergence alone.
    Supply damping for solids whose dp/ds are unspecified. Use damping=0
    for elastic fallback. Explicit material ratios always take precedence.
    For surface geometries with positive damping, integration='auto' chooses
    the grid and 'split' requests separate pole and tail grids. At depth or
    with any zero ratio all settings use an adaptive outgoing contour.
    No numerical material loss is added.
    """
    strict = _boolean(strict, "strict")
    return_info = _boolean(return_info, "return_info")
    f, r = _sensor_coordinates(frequencies, offsets, source_direction)
    from . import depth

    components = (components,) if isinstance(components, str) else tuple(dict.fromkeys(components))
    geometry = _requested_geometry(
        profile, offsets, source_depth_m, receiver_depth_m, source_direction, components
    )
    r, side = _surface_offsets(source_direction, r, geometry is not None)
    damping, receiver_floor = _sensor_limits(
        profile, damping, receiver_floor, rtol, max_refine, max_samples
    )
    _check_sensor_request(source_direction, components, profile, integration, observables)
    # Real-axis quadrature cannot resolve undamped guided poles. The same
    # outgoing contour used at depth also works at the free surface or seabed.
    if geometry is None and (integration == "contour" or profile.min_damping(damping) == 0):
        geometry = depth.positions(
            profile, offsets, source_depth_m, receiver_depth_m, source_direction, components
        )
    if geometry is not None:
        signed, zs, z = geometry
        return depth.solve(
            profile,
            f,
            signed,
            zs,
            z,
            source_direction,
            components,
            damping,
            rtol,
            max_refine,
            max_samples,
            observables,
            return_info,
            strict,
            receiver_floor,
        )
    result = {c: np.empty((len(f), len(r)), complex) for c in components}
    records = []
    cache = {}
    for i, frequency in enumerate(f):
        if float(frequency) in cache:
            checkpoint(
                "synthetic_frequency_started", frequency=float(frequency), index=i, count=len(f)
            )
            original = cache[float(frequency)]
            for c in components:
                result[c][i] = result[c][original]
            records.append(deepcopy(records[original]))
            checkpoint(
                "synthetic_frequency_finished", frequency=float(frequency), index=i, count=len(f)
            )
            continue
        cache[float(frequency)] = i
        # Material interpretation warnings belong outside the numerical
        # warning guard in _vertical_response. Resolve once for all components.
        resolved = profile.at_frequency(frequency, damping)
        if integration == "auto" and _surface_contour(resolved, frequency, r, damping, max_samples):
            signed = r if side is None else r * side
            data, checks = depth.solve(
                resolved,
                [frequency],
                signed,
                0.0,
                np.zeros_like(r),
                source_direction,
                components,
                damping,
                rtol,
                max_refine,
                max_samples,
                observables,
                True,
                strict,
                receiver_floor,
                index_start=i,
                total_count=len(f),
            )
            _store_frequency(result, data, i)
            records.append(checks[0])
            continue
        checkpoint("synthetic_frequency_started", frequency=float(frequency), index=i, count=len(f))
        if _vertical_grid(
            source_direction, components, observables, integration, frequency, r, profile
        ):
            data, record = _vertical_response(
                resolved,
                frequency,
                r,
                damping,
                rtol,
                max_refine,
                max_samples,
                receiver_floor,
                strict,
            )
            result["uz"][i] = data[0]
            records.append(record)
            checkpoint(
                "synthetic_frequency_finished", frequency=float(frequency), index=i, count=len(f)
            )
            continue
        kernel, kmax, A, B = _surface_quadrature(
            frequency, resolved, damping, source_direction, r, components, max_samples
        )

        def full(A=A, B=B, kernel=kernel):
            data = (A.value() + B.value()) / (2 * np.pi) + kernel.static
            return data * side if source_direction == "radial" else data

        history = {}
        # A custom observable may reorder or combine receivers, even at equal length.
        physical_offsets = r if observables is None else None

        def refine(region, operation, A=A, B=B, frequency=frequency):
            extra = region.growth(operation) if hasattr(region, "growth") else region.n
            if A.n + B.n + extra > max_samples:
                raise SyntheticConvergenceError(
                    f"Wavenumber sample limit reached at {frequency:g} Hz. "
                    "Try integration='contour' or increase max_samples."
                )
            getattr(region, operation)()

        value = full()
        observed = _observe(value, components, frequency, observables)
        step_ok = range_ok = tail_ok = False
        pole_change = range_change = tail_change = {}
        for _ in range(int(max_refine)):
            refine(A, "halve_step")
            new = full()
            next_observed = _observe(new, components, frequency, observables)
            pole_change = _changes(
                next_observed, observed, history, "pole_spacing", physical_offsets, receiver_floor
            )
            value, observed = new, next_observed
            if max(pole_change.values()) < rtol:
                step_ok = True
                break
        for _ in range(int(max_refine)):
            refine(B, "double_range")
            new = full()
            next_observed = _observe(new, components, frequency, observables)
            range_change = _changes(
                next_observed, observed, history, "tail_range", physical_offsets, receiver_floor
            )
            value, observed = new, next_observed
            if checks_wave.range_verified(history["tail_range"], rtol):
                range_ok = True
                break
        for _ in range(int(max_refine)):
            refine(B, "halve_step")
            new = full()
            next_observed = _observe(new, components, frequency, observables)
            tail_change = _changes(
                next_observed, observed, history, "tail_spacing", physical_offsets, receiver_floor
            )
            value, observed = new, next_observed
            if max(tail_change.values()) < rtol:
                tail_ok = True
                break
        record = {
            "receiver_floor": receiver_floor,
            "frequency": float(frequency),
            **checks_wave.convergence_scope(observables, observed),
            "range_converged": bool(range_ok),
            "step_converged": bool(step_ok and tail_ok),
            "range_change": max(range_change.values()),
            "step_change": max(max(pole_change.values()), max(tail_change.values())),
            "convergence_drivers": history,
            "observable_changes": {
                "pole_spacing": pole_change,
                "tail_range": range_change,
                "tail_spacing": tail_change,
            },
            "k_max": float(B.end),
            "n_k": A.n + B.n,
            "pole_k_max": float(kmax),
            "tail_panels": len(B.panels),
            "components": list(components),
            "source_direction": source_direction,
            "method": "shared multi-sensor integrator"
            if source_direction == "vertical"
            else source_direction + " point force: SH plus P-SV angular projection",
        }
        if not record["range_converged"] or not record["step_converged"]:
            if strict:
                raise SyntheticConvergenceError(
                    f"Sensor integration did not converge at {frequency:g} Hz. "
                    "Try integration='contour' or increase max_refine.",
                    record,
                )
            warnings.warn(
                f"Sensor integration did not converge at {frequency:g} Hz",
                RuntimeWarning,
                stacklevel=2,
            )
        for row, c in enumerate(components):
            result[c][i] = value[row]
        records.append(record)
        checkpoint(
            "synthetic_frequency_finished", frequency=float(frequency), index=i, count=len(f)
        )
    return (result, records) if return_info else result
