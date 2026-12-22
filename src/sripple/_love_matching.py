# SPDX-License-Identifier: GPL-3.0-or-later
"""Stable SH interface matching, signed half-space continuation and residues.

Finite-layer bases are even in q, avoiding branch-dependent column swaps.
The signed half-space vertical wavenumber is the continuation coordinate;
q_H=0 is regular, unlike differentiating k at a half-space branch point.
"""

from functools import lru_cache

import numpy as np
from scipy.optimize import root

from .control import checkpoint
from .profile import complex_moduli


@lru_cache(maxsize=256)
def _shear_pair(material, damping):
    """Cache frequency-independent moduli for immutable material objects."""
    elastic = material.density * material.vs**2
    return elastic, complex_moduli(material, damping)[1] - elastic


def shear(material, damping, fraction):
    elastic, increment = _shear_pair(material, damping)
    return elastic + fraction * increment


def horizontal_k(profile, omega, damping, fraction, qh):
    profile = profile.at_frequency(omega / (2 * np.pi), damping)
    mu = shear(profile.halfspace, damping, fraction)
    return complex(np.sqrt(qh * qh + profile.halfspace.density * omega * omega / mu + 0j))


def basis(q, h, z, mu, scale):
    """Centered even/odd SH basis with bounded exponentials, including q=0."""
    z = np.atleast_1d(np.asarray(z, float))
    s = z / h - 0.5
    x = q * h
    shift = abs(x.real) / 2
    plus = np.exp(x * s - shift)
    minus = np.exp(-x * s - shift)
    C = (plus + minus) / 2
    if abs(x) < 1e-5:
        S = s * (1 + (x * s) ** 2 / 6 + (x * s) ** 4 / 120) * np.exp(-shift)
    else:
        S = (plus - minus) / (2 * x)
    fields = np.empty((len(z), 2, 2), complex)
    fields[:, 0, 0] = C
    fields[:, 0, 1] = S
    fields[:, 1, 0] = (mu / scale) * q * q * h * S
    fields[:, 1, 1] = (mu / (h * scale)) * C
    return fields


def _end_basis(q, h, mu, scale):
    x = q * h
    shift = abs(x.real) / 2
    plus = np.exp(x / 2 - shift)
    minus = np.exp(-x / 2 - shift)
    C = (plus + minus) / 2
    S = (
        0.5 * (1 + x * x / 24 + x**4 / 1920) * np.exp(-shift)
        if abs(x) < 1e-5
        else (plus - minus) / (2 * x)
    )
    a = (mu / scale) * q * q * h * S
    b = mu / (h * scale) * C
    return np.array([[[C, -S], [-a, b]], [[C, S], [a, b]]], complex)


class Boundary:
    def __init__(self, profile, omega, damping, fraction, qh):
        profile = profile.at_frequency(omega / (2 * np.pi), damping)
        self.profile, self.omega, self.damping, self.fraction, self.qh = (
            profile,
            omega,
            damping,
            fraction,
            complex(qh),
        )
        self.k = horizontal_k(profile, omega, damping, fraction, qh)
        hs = profile.halfspace
        self.scale = hs.density * hs.vs * omega
        self.layers = []
        n = len(profile.layers)
        size = 2 * n + 1
        matrix = np.zeros((size, size), complex)
        for layer in profile.layers:
            mu = shear(layer, damping, fraction)
            q = complex(np.sqrt(self.k * self.k - layer.density * omega * omega / mu + 0j))
            fields = _end_basis(q, layer.thickness, mu, self.scale)
            norm = np.max(abs(fields), axis=(0, 1))
            if not np.isfinite(norm).all() or np.any(norm == 0):
                raise ValueError("Degenerate SH basis")
            fields /= norm[None, None, :]
            self.layers.append((layer, mu, q, norm, fields))
        self.mu_h = shear(hs, damping, fraction)
        half = np.array([1.0, -self.mu_h * qh / self.scale], complex)
        self.half_norm = float(np.max(abs(half)))
        self.half = half / self.half_norm
        if n:
            matrix[0, :2] = self.layers[0][4][0, 1]
            for j in range(n):
                rows = slice(1 + 2 * j, 3 + 2 * j)
                matrix[rows, 2 * j : 2 * j + 2] = self.layers[j][4][1]
                if j + 1 < n:
                    matrix[rows, 2 * j + 2 : 2 * j + 4] = -self.layers[j + 1][4][0]
                else:
                    matrix[rows, -1] = -self.half
        else:
            matrix[0, 0] = self.half[1]
        row_max = np.max(abs(matrix), axis=1)
        self.row_scale = 1 / np.maximum(row_max, np.finfo(float).tiny)
        self.matrix = matrix * self.row_scale[:, None]
        if not np.isfinite(self.matrix).all():
            raise ValueError("Non-finite SH interface matrix")

    def mode(self):
        _U, s, Vh = np.linalg.svd(self.matrix)
        return Vh[-1].conj(), float(s[-1] / max(s[0], np.finfo(float).tiny))

    def surface_displacement(self, vector):
        if not self.layers:
            return vector[-1] / self.half_norm
        layer, _mu, q, norm, fields = self.layers[0]
        x = q * layer.thickness
        if abs(x.real) < 2:
            return fields[0, 0] @ vector[:2]
        # Enforce zero surface traction analytically. Directly subtracting the
        # two evanescent columns loses tiny surface motion of buried guides.
        shift = abs(x.real) / 2
        plus = np.exp(x / 2 - shift)
        minus = np.exp(-x / 2 - shift)
        C = (plus + minus) / 2
        S = (plus - minus) / (2 * x)
        factors = np.array([norm[0] * C, norm[1] * x * x * S])
        j = int(np.argmax(abs(factors)))
        return vector[j] * np.exp(-2 * shift) / factors[j]

    def fields(self, vector, depth):
        depth = np.asarray(depth, float)
        u = np.empty(len(depth), complex)
        t = np.empty(len(depth), complex)
        edges = np.r_[0.0, np.cumsum([x[0].thickness for x in self.layers])]
        surface = self.surface_displacement(vector)
        for j, (layer, mu, q, norm, ends) in enumerate(self.layers):
            selected = (depth >= edges[j]) & (depth < edges[j + 1])
            z = depth[selected] - edges[j]
            coeff = vector[2 * j : 2 * j + 2]
            if abs((q * layer.thickness).real) > 2:
                top = surface if j == 0 else ends[0, 0] @ coeff
                bottom = ends[1, 0] @ coeff
                x = q * layer.thickness
                # Ratios of sinh evaluated without growing exponentials.
                den = -np.expm1(-2 * x)
                ftop = np.exp(-q * z) * (-np.expm1(-2 * q * (layer.thickness - z))) / den
                fbottom = np.exp(-q * (layer.thickness - z)) * (-np.expm1(-2 * q * z)) / den
                ctop = np.exp(-q * z) * (1 + np.exp(-2 * q * (layer.thickness - z))) / den
                cbottom = np.exp(-q * (layer.thickness - z)) * (1 + np.exp(-2 * q * z)) / den
                u[selected] = top * ftop + bottom * fbottom
                t[selected] = mu * q * (-top * ctop + bottom * cbottom)
            else:
                values = basis(q, layer.thickness, z, mu, self.scale) / norm[None, None, :]
                u[selected] = values[:, 0] @ coeff
                t[selected] = self.scale * (values[:, 1] @ coeff)
        selected = depth >= edges[-1]
        u[selected] = (vector[-1] / self.half_norm) * np.exp(
            -self.qh * (depth[selected] - edges[-1])
        )
        t[selected] = -self.mu_h * self.qh * u[selected]
        at_surface = depth == 0.0
        u[at_surface] = surface
        t[at_surface] = 0.0
        return u, t


class Frame:
    """A mode-local Schur complement with all other singular directions removed."""

    def __init__(self, boundary):
        U, _s, Vh = np.linalg.svd(boundary.matrix)
        self.left = U.conj().T
        self.right = Vh.conj().T

    def value(self, boundary):
        matrix = self.left @ boundary.matrix @ self.right
        if len(matrix) == 1:
            return matrix[0, 0]
        try:
            return matrix[-1, -1] - matrix[-1, :-1] @ np.linalg.solve(
                matrix[:-1, :-1], matrix[:-1, -1]
            )
        except np.linalg.LinAlgError:
            return complex(np.nan, np.nan)


def polish(profile, w, damping, fraction, qh, options):
    """Correct one predicted root, retaining the interface-residual acceptance test.

    A safeguarded local complex Newton iteration avoids repeated real-system
    evaluations. The established two-real-variable solve remains the fallback.
    Every path is finally tested against the same singular-value tolerance;
    root-neighbourhood and identity tests are performed by the caller.
    """
    start = Boundary(profile, w, damping, fraction, qh)
    frame = Frame(start)
    scale = max(abs(start.k), abs(qh), 1e-12)
    # Cache scalar residuals only; retaining each dense interface matrix would
    # multiply peak memory by the number of correction evaluations.
    memo = {0j: frame.value(start)}

    def evaluate(z):
        checkpoint()
        if z not in memo:
            boundary = Boundary(profile, w, damping, fraction, qh + scale * z)
            memo[z] = frame.value(boundary)
        return memo[z]

    z = 0j
    for _iteration in range(min(8, options.max_root_evaluations // 3)):
        value = evaluate(z)
        h = 1e-6
        derivative = (evaluate(z + h) - evaluate(z - h)) / (2 * h)
        if not np.isfinite(derivative) or abs(derivative) == 0:
            break
        correction = value / derivative
        if not np.isfinite(correction) or abs(correction) > 0.25:
            break
        z -= correction
        if abs(correction) < 1e-11:
            candidate = Boundary(profile, w, damping, fraction, qh + scale * z)
            vector, residual = candidate.mode()
            if residual <= options.residual_tolerance:
                return candidate.qh, candidate, vector, residual
            break

    def fun(x):
        value = evaluate(complex(*x))
        return [value.real, value.imag]

    # Restart at the original predictor if Newton did not establish a root.
    solved = root(fun, [0.0, 0.0], tol=1e-11, options={"maxfev": options.max_root_evaluations})
    q = qh + scale * complex(*solved.x)
    boundary = Boundary(profile, w, damping, fraction, q)
    vector, residual = boundary.mode()
    if not np.isfinite(q) or residual > options.residual_tolerance:
        raise ValueError("SH interface correction did not converge")
    return q, boundary, vector, residual


def tangent(profile, w, damping, fraction, qh):
    base = Boundary(profile, w, damping, fraction, qh)
    U, _s, Vh = np.linalg.svd(base.matrix)
    left = U[:, -1].conj()
    right = Vh[-1].conj()
    h = 1e-6 * max(abs(base.k), abs(qh), 1e-12)
    dl = 1e-5
    dq = (
        Boundary(profile, w, damping, fraction, qh + h).matrix
        - Boundary(profile, w, damping, fraction, qh - h).matrix
    ) / (2 * h)
    dm = (
        Boundary(profile, w, damping, fraction + dl, qh).matrix
        - Boundary(profile, w, damping, fraction - dl, qh).matrix
    ) / (2 * dl)
    denominator = left @ dq @ right
    if not np.isfinite(denominator) or denominator == 0:
        raise ValueError("Unresolved SH continuation tangent")
    return -(left @ dm @ right) / denominator


def separation(values):
    values = np.asarray(values, complex)
    if len(values) == 1:
        return np.array([max(abs(values[0]), 1e-12)])
    distance = abs(values[:, None] - values[None, :])
    np.fill_diagonal(distance, np.inf)
    return distance.min(axis=1)


def continue_modes(profile, w, damping, seeds, options, step_factor=1.0):
    """Collective predictor/corrector with disjoint root-neighbourhood checks."""
    hs = profile.halfspace
    cut = w / hs.vs
    qs = np.sqrt(np.maximum(np.asarray(seeds) ** 2 - cut * cut, 0.0)).astype(complex)
    # Polish the elastic seeds against the well-conditioned interface system.
    for j, q in enumerate(qs):
        qs[j] = polish(profile, w, damping, 0.0, q, options)[0]
    unchanged = all(
        shear(m, damping, 0.0) == shear(m, damping, 1.0) for m in profile.layers + (hs,)
    )
    if unchanged:
        return qs, {"accepted_steps": 0, "retried_steps": 0, "minimum_step": 0.0}
    fraction = 0.0
    step = options.continuation_step * step_factor
    accepted = retried = 0
    minimum = 1.0
    derivatives = None
    while fraction < 1:
        if accepted + retried >= options.max_continuation_steps:
            raise ValueError("SH continuation work limit exceeded")
        checkpoint("love_continuation", loss_fraction=fraction)
        trial = min(step, 1 - fraction)
        if derivatives is None:
            derivatives = np.array([tangent(profile, w, damping, fraction, q) for q in qs])
        predicted = qs + trial * derivatives
        next_fraction = fraction + trial
        predicted_k = np.array(
            [horizontal_k(profile, w, damping, next_fraction, q) for q in predicted]
        )
        gap_q = separation(predicted)
        gap_k = separation(predicted_k)
        next_q = []
        valid = True
        try:
            for j, prediction in enumerate(predicted):
                q, b, _vector, _residual = polish(
                    profile, w, damping, next_fraction, prediction, options
                )
                if (
                    abs(q - prediction) > 0.2 * gap_q[j]
                    or abs(b.k - predicted_k[j]) > 0.2 * gap_k[j]
                    or b.k.real <= 0
                    or b.k.imag < -1e-10 * abs(b.k)
                ):
                    valid = False
                    break
                next_q.append(q)
            if valid:
                values = np.asarray(next_q)
                # One-to-one correspondence: no two seeds may claim one root.
                if len(values) > 1 and np.any(separation(values) < 0.25 * gap_q):
                    valid = False
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            valid = False
        if not valid:
            step = trial / 2
            retried += 1
            if step < options.minimum_continuation_step:
                raise ValueError(
                    f"Unresolved SH branch association at loss fraction {fraction:g}; distinct-root checks failed"
                )
            continue
        qs = np.asarray(next_q)
        fraction = next_fraction
        accepted += 1
        minimum = min(minimum, trial)
        derivatives = None
        step = min(options.continuation_step * step_factor, trial * 1.5)
    return qs, {
        "accepted_steps": accepted,
        "retried_steps": retried,
        "minimum_step": float(minimum),
    }


@lru_cache(maxsize=4)
def gauss(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x + 1) / 2, w / 2


def residue(boundary, vector, options):
    """k*res(G_SH)=u(0)^2 / [2 integral mu*u(z)^2 dz], without conjugation.

    Uses analytic layer integrals and an independently sampled composite Gauss
    check. The half-space tail is integrated analytically. This avoids taking
    differences of an ill-conditioned surface admittance for buried modes.
    """
    analytic = 0j
    numeric = 0j
    terms = []
    for j, (layer, mu, q, norm, _ends) in enumerate(boundary.layers):
        a, b = vector[2 * j : 2 * j + 2] / norm
        x = q * layer.thickness
        h = layer.thickness
        shift = abs(x.real)
        e = np.exp(-shift)
        if abs(x) < 1e-3:
            Ie = h * e * (1 + x * x / 12 + x**4 / 240 + x**6 / 10080)
            Io = h * e * (1 / 12 + x * x / 240 + x**4 / 10080 + x**6 / 725760)
        else:
            S = (np.exp(x - shift) - np.exp(-x - shift)) / 2
            Ie = 0.5 * h * (e + S / x)
            Io = 0.5 * h * (S / x - e) / (x * x)
        term = mu * (a * a * Ie + b * b * Io)
        analytic += term
        terms.append(abs(term))
        segments = max(1, int(np.ceil(abs(x) / 2)))
        if segments > options.max_phase_steps:
            raise ValueError("SH residue quadrature work limit exceeded")
        nodes, weights = gauss(8)
        z = (np.arange(segments)[:, None] + nodes) * h / segments
        values = basis(q, h, z.ravel(), mu, boundary.scale)[:, 0]
        displacement = values @ np.array([a, b])
        numeric += (
            mu * np.sum(displacement.reshape(segments, 8) ** 2 * weights[None, :]) * h / segments
        )
    tail = boundary.mu_h * (vector[-1] / boundary.half_norm) ** 2 / (2 * boundary.qh)
    analytic += tail
    numeric += tail
    terms.append(abs(tail))
    if abs(analytic) < 1e-12 * max(sum(terms), np.finfo(float).tiny):
        raise ValueError("Nearly self-orthogonal SH mode: unresolved residue")
    error = abs(analytic - numeric) / max(abs(analytic), np.finfo(float).tiny)
    if not np.isfinite(error) or error > options.derivative_rtol:
        raise ValueError("SH residue integral did not stabilize")
    surface = boundary.surface_displacement(vector)
    coefficient = abs(surface * surface / (2 * analytic))
    if not np.isfinite(coefficient):
        raise ValueError("Non-finite SH modal coefficient")
    return float(coefficient), float(error)
