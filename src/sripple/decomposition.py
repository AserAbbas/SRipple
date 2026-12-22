# SPDX-License-Identifier: GPL-3.0-or-later
"""Vertical ground or seabed response to a unit vertical harmonic force.

Convention exp(-i omega t), downward positive. See METHODS.md for
the choice of contours and the scope of the elastic comparison.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy import special
from scipy.special import jv, k0, roots_legendre

from .continuum import solve_continuum_modes
from .control import checkpoint, controlled
from .exact import _layer_coordinates, _round_trip, _vsqrt, _wave_bases
from .profile import _boolean, _damping_ratio, _real_scalar, complex_speeds
from .tlm import compute_modes


class DecompositionError(RuntimeError):
    """The requested split could not be resolved reliably."""


def _finite_depths(profile):
    values = [layer.thickness for layer in profile.layers]
    if profile.water is not None:
        values.append(profile.water.depth)
    return values


def _fluid_pair(water, w, k):
    """Finite pressure-release column, scaled to avoid overflow at large kH."""
    # Dong et al. (2021), Eqs. 11–14: continuity of normal motion and traction,
    # free sea surface. As in continuum._water_terms, C and P are scaled
    # together. Both are even in q. No outgoing water half-space cut is added.
    q = np.sqrt(k * k - (w / water.sound_speed) ** 2 + 0j)
    x = q * water.depth
    shift = abs(x.real)
    a, b = np.exp(x - shift), np.exp(-x - shift)
    small = abs(x) < 1e-5
    s = (a - b) / (2 * np.where(small, 1.0, q))
    s = np.where(small, water.depth * (1 + x * x / 6 + x**4 / 120) * np.exp(-shift), s)
    return (a + b) / 2, water.density * w * w * s, shift


def _loaded_response(water, w, k, num, det, determinant, phase=1.0, log_scale=0.0):
    # Gdry = N/D. exact.vertical_green uses -(Z + K e_z e_z^T)^(-1)_zz.
    # Hence Gwet = C N / (C D - P N), K=P/C. Never divide by C, which
    # vanishes at standing-wave resonances of the uncoupled water column.
    if water is not None:
        C, P, shift = _fluid_pair(water, w, k)
        num, det = C * num, C * det - P * num
        if determinant == "scaled":
            log_scale = log_scale + shift
    if determinant == "scaled":
        return det * phase, log_scale
    if determinant:
        return det * phase
    return num / det


def _trim_halfspace(profile, damping):
    """Ignore a fictitious boundary only if all resolved material properties match."""
    hs = profile.halfspace
    count = len(profile.layers)
    if not count:
        return profile
    speeds = complex_speeds(hs, damping)
    while count:
        layer = profile.layers[count - 1]
        if layer.density != hs.density or complex_speeds(layer, damping) != speeds:
            break
        count -= 1
    if count == len(profile.layers):
        return profile
    return replace(profile, layers=profile.layers[:count])


def _matched_shear_base(profile, w, k, damping, p, vs):
    """Propagate the P potential across basal interfaces transparent to SV."""
    # Haskell (1953), Sec. 2, displacement and stress columns as in exact._eigvectors.
    # Equal density and complex shear speed give identical SV columns, even on
    # the opposite bank of the SV cut. The reflection solve has a singular
    # incoming basis there. Keep that SV column, and continue the P potential
    # and its downward derivative directly. This retains every P contrast.
    count = len(profile.layers)
    phi, derivative = np.ones_like(p), -p
    shift = 0.0
    while count:
        layer = profile.layers[count - 1]
        vp, shear = complex_speeds(layer, damping)
        if layer.density != profile.halfspace.density or shear != vs:
            break
        q = _vsqrt(k * k - (w / vp) ** 2 + 0j)
        x = q * layer.thickness
        # Divide both columns of the scalar transfer matrix by the same
        # positive exponential. It cancels in Gzz. Restore it in log determinants.
        scale = abs(x.real)
        a, b = np.exp(x - scale), np.exp(-x - scale)
        cosine = (a + b) / 2
        small = abs(x) < 1.0e-5
        sine = (a - b) / (2 * np.where(small, 1.0, q))
        sine[small] = (
            layer.thickness
            * (1 + x[small] ** 2 / 6 + x[small] ** 4 / 120)
            * np.exp(-scale[small])
        )
        phi, derivative = (
            cosine * phi - sine * derivative,
            cosine * derivative - q * q * sine * phi,
        )
        shift = shift + scale
        count -= 1
    return count, phi, derivative, shift


def _condition_base(k, w, vp, vs, mu, p, s, u, stress):
    """Keep the selected P and SV sheets, even on a reflected contour.

    As in exact._condition_columns, form (S + i sign P) k²/b when
    p and s approach the same signed k. Opposite sheets already span
    independent directions. Return the reciprocal determinant multiplier.
    """
    a, b = (w / vp) ** 2, (w / vs) ** 2
    mask = (abs(k) > 16 * max(abs(w / vp), abs(w / vs))) & (abs(p + s) > abs(k))
    if not mask.any():
        return 1.0
    x = k[mask]
    sign = np.where(abs(p[mask] - x) < abs(p[mask] + x), 1.0, -1.0)
    pk = x / (x + sign * p[mask])
    sk = x / (x + sign * s[mask])
    u[mask, 0, 1] = -sign * x * sk
    u[mask, 1, 1] = 1j * x * (a / b) * pk
    stress[mask, 0, 1] = mu * x**2 * (1 - 2 * (a / b) * pk)
    stress[mask, 1, 1] = 1j * sign * mu * x**2 * (2 * sk - 1)
    factor = np.ones_like(k, dtype=complex)
    factor[mask] = b / x**2
    return factor


def _rayleigh_determinant(k, w, vp, vs, p, s):
    """Evaluate (2k²-b)²-4k²ps without subtracting two large k⁴ terms."""
    a, b = (w / vp) ** 2, (w / vs) ** 2
    k2 = k * k
    denom = k2 + p * s
    use = (abs(k) > 16 * abs(w / vs)) & (abs(denom) > abs(k2))
    difference = ((a + b) * k2 - a * b) / np.where(use, denom, 1.0)
    return np.where(
        use, b**2 + 4 * k2 * (difference - b), (2 * k2 - b) ** 2 - 4 * k2 * p * s
    )


def _response(profile, w, k, damping, roots=None, *, determinant=False):
    """Surface Gzz on the requested half-space sheet, using bounded layer bases."""
    hs = profile.halfspace
    vp, vs = complex_speeds(hs, damping)
    if roots is None:
        roots = [_vsqrt(k * k - (w / v) ** 2) for v in (vp, vs)]
    p, s = roots
    mu = hs.density * vs**2
    t = mu * (2 * k * k - (w / vs) ** 2)
    if not profile.layers:
        # Eliminate the two outgoing P/SV coefficients under zero shear and
        # unit normal loading (Haskell 1953, Sec. 2, for the wave basis).
        # The denominator contains the unsquared Rayleigh determinant.
        num = -p * (w / vs) ** 2
        det = mu * _rayleigh_determinant(k, w, vp, vs, p, s)
        return _loaded_response(profile.water, w, k, num, det, determinant)

    # Propagate two independent radiating solutions upward. Reflection
    # matrices avoid growing exp(+qh) and a large global system per k.
    def pair(a, b, c, d):
        return np.stack((a, b, c, d), axis=-1).reshape(-1, 2, 2)

    def right(a, b):
        return np.linalg.solve(b.transpose(0, 2, 1), a.transpose(0, 2, 1)).transpose(
            0, 2, 1
        )

    # Gzz is even in horizontal wavenumber. Choose the common sign for
    # all layers so rationalized k+p and k+s remain well-conditioned.
    k = np.where((k.real < 0) | ((k.real == 0) & (k.imag > 0)), -k, k)
    phase = 1.0
    basal = profile.layers[-1]
    if basal.density == hs.density and complex_speeds(basal, damping)[1] == vs:
        count, phi, derivative, log_scale = _matched_shear_base(
            profile, w, k, damping, p, vs
        )
        u = pair(1j * k * phi, s, derivative, 1j * k)
        stress = pair(2j * mu * k * derivative, -t, t * phi, -2j * mu * k * s)
    else:
        count = len(profile.layers)
        log_scale = 0.0
        u = pair(1j * k, s, -p, 1j * k)
        stress = pair(-2j * mu * k * p, -t, t, -2j * mu * k * s)

        phase = _condition_base(k, w, vp, vs, mu, p, s, u, stress)

    def det2(a):
        return a[:, 0, 0] * a[:, 1, 1] - a[:, 0, 1] * a[:, 1, 0]

    for layer in reversed(profile.layers[:count]):
        z = right(stress, u)
        vp, vs = complex_speeds(layer, damping)
        down, up, p, s = _wave_bases(k, w, vp, vs, layer.density)
        d = np.exp(-layer.thickness * np.column_stack((p, s)))
        change = _layer_coordinates(
            k, w, vp, vs, layer.density, layer.thickness, down, up, p, s, d
        )
        interface = up[:, 2:] - z @ up[:, :2]
        if determinant:
            # Retain the eliminated interface determinants. A compliance
            # zero can otherwise obscure a neighbouring weak pole.
            phase = phase * det2(u) * det2(interface)
            if change is not None:
                # Both the upgoing interface and downgoing top basis
                # acquire k²/b. Undo both factors in the pole determinant.
                idx = change[0]
                phase[idx] *= ((w / vs) / k[idx]) ** 4
            norm = np.maximum(abs(phase), 1e-300)
            if determinant == "scaled":
                log_scale += np.log(norm)
            phase = phase / norm
        ref = np.linalg.solve(interface, z @ down[:, :2] - down[:, 2:])
        top = down + up @ _round_trip(ref, d, change)
        u, stress = top[:, :2], top[:, 2:]
    # Evaluate this quotient directly: the reciprocal Green function goes
    # smoothly to zero at the root in the additional-pole search.
    num = u[:, 1, 0] * stress[:, 0, 1] - u[:, 1, 1] * stress[:, 0, 0]
    return _loaded_response(
        profile.water, w, k, num, det2(stress), determinant, phase, log_scale
    )


def _modes(profile, f, damping):
    # Keep the independent pole search on its established reference path.
    seeds = compute_modes(
        profile, [f], damping=damping, amplitudes=False, damped_solver="dense"
    )
    refined = solve_continuum_modes(
        profile, [f], seeds.complex_wavenumber, damping=damping, strict=False
    )
    k = refined.complex_wavenumber[0, refined.accepted[0]]
    if not k.size:
        raise DecompositionError(f"No resolved guided pole at {f:g} Hz")
    return k[np.argsort(-k.real)]


def _rayleigh(profile, w, k, r, damping):
    # Residue term of the cylindrical transform (Wu et al. 2025, Sec. 2,
    # METHODS.md). SRipple uses outgoing H0^(1) with exp(-i*w*t).
    step = k.real * 1e-6
    # Estimate the residue of a simple pole by a symmetric difference.
    c = (
        0.25j
        * k
        * step
        * (
            _response(profile, w, k + step, damping)
            - _response(profile, w, k - step, damping)
        )
    )
    return c[:, None] * hankel1(0, np.outer(k, r))


def _panels(edges, order):
    nodes, weights = roots_legendre(order)
    half = np.diff(edges)[:, None] * 0.5
    return (edges[:-1, None] + half * (nodes + 1)).ravel(), (half * weights).ravel()


def _hankel(order, z, sign):
    """Evaluate decaying Hankel tails without calling the unscaled kernel there."""
    direct = special.hankel1 if sign == 1 else special.hankel2
    # In SciPy 1.15.3 the unscaled tail can be nonfinite or spuriously
    # large but finite around |Im(z)| = 665. Switch well before that
    # boundary. This is a numerical guard, not a physical cutoff.
    z = np.asarray(z)
    decay = sign * z.imag
    tail = decay > 600.0
    if np.any(tail):
        values = np.full(z.shape, np.nan, dtype=complex)
        values[~tail] = direct(order, z[~tail])
    else:
        values = direct(order, z)
    if np.isfinite(values).all():
        return values
    retry = ~np.isfinite(values) & np.isfinite(z) & (decay > 0)
    if not np.any(retry):
        return values
    # Undo SciPy's exp(-i*z) or exp(+i*z) scaling, respectively.
    # Singularities and unresolved values must still fail the row check.
    scaled = special.hankel1e if sign == 1 else special.hankel2e
    arg = z[retry]
    result = np.asarray(values).copy()
    with np.errstate(under="ignore"):
        result[retry] = scaled(order, arg) * np.exp(sign * 1j * arg)
    return result[()] if result.ndim == 0 else result


def hankel1(order, z):
    return _hankel(order, z, 1)


def hankel2(order, z):
    return _hankel(order, z, -1)


def _transform(z, weight, r, kernel):
    """Evaluate the transform in bounded blocks for long receiver arrays."""
    out = np.empty(len(r), complex)
    chunk = max(1, 250000 // len(z))
    for i in range(0, len(r), chunk):
        checkpoint()
        sl = slice(i, i + chunk)
        x = np.outer(z, r[sl])
        out[sl] = weight @ (k0(x) if kernel is k0 else kernel(0, x))
    return out


class _GridLimit(DecompositionError):
    pass


def _budget(n, order):
    if n * order > 300000:
        raise _GridLimit("Integration grid too large. Split the receiver range.")


def _elastic(profile, w, r, order):
    # Tokimatsu & Tamura (1995), eq. 15. Im Gzz on k=-iy corresponds
    # to Re(Y14/Y24) there because Gzz contains the factor k/omega^2.
    kp, ks = w / np.array(complex_speeds(profile.halfspace, 0)).real
    real_axis = np.zeros(len(r), complex)
    for lo, hi in [(0, kp), (kp, ks)]:
        count = max(48, int((hi - lo) * max(r) / 9))
        _budget(count, order)
        t, wt = _panels(np.linspace(0, np.pi / 2, count + 1), order)
        x = lo + (hi - lo) * np.sin(t) ** 2
        g = _response(profile, w, x, 0)
        weights = wt * (hi - lo) * np.sin(2 * t) * x * g.imag
        real_axis += _transform(x, weights, r, hankel1)
    limit = 36 / min(r)
    height = sum(_finite_depths(profile))
    count = max(96, int(limit * height / 3))
    # Subdivide the work, not the quadrature rule. A short first offset
    # can require more nodes than fit in one response evaluation.
    if count * order > 6000000:
        raise _GridLimit("Imaginary-axis integration exceeds the work limit.")
    edges = np.linspace(0, np.sqrt(limit), count + 1)
    batch = max(1, 65536 // order)
    imag_axis = np.zeros(len(r), complex)
    for i in range(0, count, batch):
        checkpoint()
        t, wt = _panels(edges[i : i + batch + 1], order)
        y = t * t
        g = _response(profile, w, -1j * y, 0)
        imag_axis += _transform(y, wt * 2 * t * y * g.imag, r, k0)
    return 1j * real_axis / (2 * np.pi), imag_axis / np.pi**2


def _adaptive_imaginary(profile, w, r, total, rtol, poles):
    """Reintegrate the elastic imaginary axis with local error control.

    A narrow resonance can lie on either side of the integration path.
    Estimate error before summing across panels, so cancellations between
    panels cannot disguise a change. Refine the panels carrying most of
    the estimated error. The direct displacement only sets the scale.
    """
    limit = 36 / min(r)
    height = sum(_finite_depths(profile))
    count = max(128, int(limit * height))
    _budget(count, 32)
    edges = np.linspace(0, np.sqrt(limit), count + 1)
    # Near-axis poles can be narrower than the distance between two
    # quadrature points. Seed panels on both flanks before estimating error.
    if len(poles):
        z = np.asarray(poles)
        z = z[(z.imag < limit) & (z.real < 0.5 / max(height, 1e-12))]
        widths = np.array([-64.0, -16.0, -4.0, -1.0, 0.0, 1.0, 4.0, 16.0, 64.0])
        y0 = z.imag[:, None] + z.real[:, None] * widths
        edges = np.unique(np.r_[edges, np.sqrt(y0[(y0 > 0) & (y0 < limit)])])
    lo, hi = edges[:-1], edges[1:]
    value = np.zeros_like(r)
    error = np.zeros_like(r)
    floors = np.maximum(abs(total), max(1e-12 * abs(total).max(), 1e-300))

    def integrate(order):
        nodes, weights = roots_legendre(order)
        half = (hi - lo)[:, None] / 2
        t = lo[:, None] + half * (nodes + 1)
        y = t * t
        g = _response(profile, w, -1j * y.ravel(), 0).imag.reshape(y.shape)
        v = half * weights * 2 * t * y * g / np.pi**2
        panels = np.empty((len(lo), len(r)))
        batch = max(1, 250000 // y.size)
        for j in range(0, len(r), batch):
            sl = slice(j, j + batch)
            panels[:, sl] = np.einsum("ij,ijk->ik", v, k0(y[:, :, None] * r[sl]))
        return panels

    for level in range(26):
        checkpoint()
        fine = integrate(32)
        local = abs(fine - integrate(16))
        estimate = (error + local.sum(0)) / floors
        if estimate.max() < rtol / 10 or level == 25:
            return value + fine.sum(0), estimate
        scores = (local / floors).max(axis=1)
        refine = scores > rtol / (300 * len(scores))
        value += fine[~refine].sum(0)
        error += local[~refine].sum(0)
        lo, hi = lo[refine], hi[refine]
        mid = (lo + hi) / 2
        lo, hi = np.r_[lo, mid], np.r_[mid, hi]
        _budget(len(lo), 32)


def _cuts(profile, w, r, damping, order, slope):
    # Wu et al. (2025), Fig. 1, illustrates how cuts change the exposed poles.
    # SRipple chooses slope=0 or 0.5 and the variable t^2 along each cut.
    # Compare coherent sums when paths differ, including any additional poles.
    # Jump on the right bank minus the left bank. Flip only the
    # selected root and continue the other on the same sheet.
    hs = profile.halfspace
    branch = w / np.array(complex_speeds(hs, damping))
    high = 36 / min(r)
    low = min(high, min(abs(branch))) * 1e-5
    edges = np.sqrt(np.r_[0.0, np.geomspace(low, high, 42)])
    if order > 1024:
        # A narrow peak near a cut can lie between high-order nodes. Split
        # each panel before increasing the work further. Keep the same path.
        pieces, order = order // 128, 128
        _budget((len(edges) - 1) * pieces, order)
        inner = np.linspace(edges[:-1], edges[1:], pieces, endpoint=False, axis=1)
        edges = np.r_[inner.ravel(), edges[-1]]
    t, wt = _panels(edges, order)
    fields = []
    direction = slope + 1j
    for j, start in enumerate(branch):
        z = start + direction * t * t
        q = _sheet(z, branch, slope)
        q[j] = np.sqrt(z + start) * np.sqrt(z - start)
        jump = _response(profile, w, z, damping, q)
        q[j] *= -1
        jump -= _response(profile, w, z, damping, q)
        weight = direction * wt * 2 * t * z * jump / (4 * np.pi)
        fields.append(_transform(z, weight, r, hankel1))
    return tuple(fields)


def _sheet(z, branch, slope):
    roots = []
    for start in branch:
        d = z - start
        q = np.sqrt(z + start) * np.sqrt(d)
        roots.append(np.where((d.imag > 0) & (d.real < slope * d.imag), -q, q))
    return roots


def _halfspace_poles(profile, w, r, damping, slope):
    # The squared Rayleigh equation also has roots on other sheets.
    # Check the unsquared determinant on the actual integration sheet.
    hs = profile.halfspace
    kp, ks = w / np.array(complex_speeds(hs, damping), complex)
    beta = (kp / ks) ** 2
    squared = np.roots([1, -8, 24 - 16 * beta, -16 * (1 - beta)])
    primary = min(squared, key=lambda x: abs(x - 0.85))
    modes, extra = [], []
    for root in squared:
        z = ks / np.sqrt(root)
        if z.imag < -1e-10 * abs(z):
            continue
        if abs(z.imag) < 1e-12 * abs(z):
            z = complex(z.real)
        p, s = _sheet(z, (kp, ks), slope)
        if abs((2 * z * z - ks * ks) ** 2 - 4 * z * z * p * s) > 1e-8 * abs(ks) ** 4:
            continue
        derivative = (
            8 * z * (2 * z * z - ks * ks) - 8 * z * p * s - 4 * z**3 * (s / p + p / s)
        )
        mu = hs.density * (w / ks) ** 2
        c = -0.5j * z * p * ks**2 / (mu * derivative)
        field = c * hankel1(0, z * r)
        (modes if root == primary else extra).append((z, field))
    if len(modes) != 1:
        raise DecompositionError(
            "Cannot identify the Rayleigh pole on the selected contour."
        )
    z, field = modes[0]
    return (
        np.array([z]),
        field[None, :],
        sum((x[1] for x in extra), np.zeros_like(r, complex)),
    )


def _direct(profile, w, r, damping, order):
    """Independent inverse transform of Gzz. Pass below the real-axis
    singularities, then turn the two Hankel tails into their decay sectors.
    This integral does not use a mode count or any branch-jump amplitudes.
    """
    edge = 1.6 * w / profile.vs_min
    depth = min(1.9 / max(r), 0.02 * w / profile.halfspace.vs)
    vertices = [0, -1j * depth, edge - 1j * depth, edge]
    u = np.zeros(len(r), complex)
    for start, end in zip(vertices, vertices[1:]):
        count = max(1, int(abs(end - start) / depth / 3))
        _budget(count, order)
        k, wt = _panels(np.linspace(start, end, count + 1), order)
        g = _response(profile, w, k, damping)
        u += _transform(k, k * wt * g, r, jv)
    y, wt = _panels(np.r_[0.0, np.geomspace(depth * 1e-4, 36 / min(r), 36)], order)
    for direction, kernel in [(1 + 1j, hankel1), (1 - 1j, hankel2)]:
        k = edge + direction * y
        g = _response(profile, w, k, damping)
        u += 0.5 * direction * _transform(k, k * wt * g, r, kernel)
    return u / (2 * np.pi)


def _search_lengths(profile, scale):
    # Do not widen the entire pole search like 1/H for a vanishing water
    # column. The real model thickness is always used in the wave equations.
    lengths = _finite_depths(profile)
    if profile.water is not None:
        lengths[-1] = max(lengths[-1], 0.25 / scale)
    return sum(lengths), min(lengths)


def _elastic_poles(profile, w, r, k, total, base, rtol):
    """Find axis-contour poles, exploiting lossless reflection symmetry.

    Avoid winding cells that straddle the imaginary-axis cut. Cluster samples
    on its positive side and at small imaginary wavenumber. A physical pair
    z and -conj(z) must have two separately verified residues. The direct
    transform is used only to decide whether further refinement is needed.
    """
    scale = w / profile.vs_min
    h, length = _search_lengths(profile, scale)
    top = min(max(18.0, -np.log(rtol) + 8) / min(r), max(2 * scale, 220 / length))
    width = max(1.45 * scale, 6 / length)
    found = []
    extra = np.zeros_like(r, complex)

    def green(z):
        return _response(profile, w, z, 0)

    def det(z):
        return _response(profile, w, z, 0, determinant="scaled")

    for level, density in enumerate((0.65, 0.32, 0.16)):
        checkpoint()
        # Smallest cells beside the cut, wider cells farther away.
        step = max(density / h, top / (2000 * (level + 1)))
        xmax = width * (1 + 0.25 * level)
        xs = np.r_[
            1e-10 * min(scale, 1 / h),
            np.geomspace(step * 0.002, step, 9),
            np.arange(2 * step, xmax + step, max(step, xmax / 400)),
        ]
        ys = np.arange(0.37 * step, top + step, step)
        ys = np.r_[1e-10 * min(scale, 1 / h), ys]
        seeds = []
        prev = None
        for i in range(0, len(ys), 64):
            checkpoint()
            zz = xs[None, :] + 1j * ys[i : i + 64, None]
            v = _response(profile, w, zz.ravel(), 0, determinant=True).reshape(zz.shape)
            if prev is not None:
                v = np.vstack([prev, v])
            prev = v[-1:]
            with np.errstate(all="ignore"):
                a = np.angle(v[:, 1:] / v[:, :-1])
                b = np.angle(v[1:] / v[:-1])
                iy, ix = np.where(a[:-1] + b[:, 1:] - a[1:] - b[:, :-1] > 5)
            iy += max(0, i - 1)
            seeds.extend((xs[ix] + xs[ix + 1] + 1j * (ys[iy] + ys[iy + 1])) / 2)
        # The grid can miss a pole near the imaginary axis or a branch point.
        z = np.r_[seeds, 0.05 * step + 1j * ys[1:], xs[xs > step] + 0.1j * step]
        delta = 2e-7 * max(scale, 1 / h)
        roots = []
        with np.errstate(all="ignore"):
            for _ in range(16):
                if not z.size:
                    break
                v, log_scale = det(np.r_[z, z + delta, z - delta])
                centre, plus, minus = np.split(v, 3)
                a, b, c = np.split(log_scale, 3)
                dz = 2 * delta * centre / (plus * np.exp(b - a) - minus * np.exp(c - a))
                ok = abs(dz) < 1e-10 * scale
                roots.extend(z[ok])
                z = (z - dz / np.maximum(1, abs(dz) / (3 * step)))[~ok]
                z = z[
                    (z.imag > 0)
                    & (z.real > 0)
                    & (z.imag < top)
                    & (z.real < xmax)
                    & np.isfinite(z)
                ]
        unique = []
        for z in roots:
            if (
                z.imag < 1e-11 * scale
                or z.real < 1e-11 * scale
                or np.min(abs(z - k)) < 4 * delta
            ):
                continue
            if any(abs(z - y) < 4 * delta for y in found + unique):
                continue
            unique.append(z)
        if unique:
            z = np.array(unique)
            z = np.r_[z, -z.conj()]
            dx = np.minimum(delta, 0.1 * abs(z.real))
            with np.errstate(all="ignore"):

                def residue(d, z=z):
                    return 0.25j * z * d * (green(z + d) - green(z - d))

                coarse, fine = residue(dx), residue(dx * 0.5)
                ok = np.isfinite(fine) & (abs(coarse - fine) < 0.001 * abs(fine))
                ok &= abs(green(z + dx) / green(z)) < 0.02
            # Both sides must pass. Keep the full pair or neither.
            both = np.logical_and(*np.split(ok, 2))
            found.extend(np.array(unique)[both])
            use = np.tile(both, 2)
            if use.any():
                extra += _transform(z[use], fine[use], r, hankel1)
        if _relative(total - base - extra, total) <= rtol / 5:
            break
    return extra, found


def _near_cut_seeds(profile, w, damping, branch, slope):
    """Resolve weak poles on land or under water very close to a solid branch point.

    SRipple refinement. Use z=b+u² locally to remove the square-root
    singularity of the selected vertical slowness. Only return candidates
    on the requested sheet. The search below independently checks the
    Green function and two residue steps before including any term.
    """
    poles = []
    for index, b in enumerate(branch):

        def determinant(u, b=b, index=index):
            z = b + u * u
            roots = _sheet(z, branch, slope)
            roots[index] = np.sqrt(z + b) * u
            return _response(profile, w, z, damping, roots, determinant=True)

        scale = np.sqrt(abs(b))
        step = scale * 1e-6
        u = scale * np.r_[0j, 0.02 * np.exp(1j * np.arange(6))]
        with np.errstate(all="ignore"):
            for _ in range(12):
                diff = determinant(u + step) - determinant(u - step)
                du = 2 * step * determinant(u) / diff
                u = u - du
                u = u[np.isfinite(u) & (abs(u) < 0.25 * scale)]
                if not len(u) or np.all(abs(du) < 1e-10 * scale):
                    break
        if len(u):
            z = b + u * u
            sheet = _sheet(z, branch, slope)[index]
            same = abs(sheet - np.sqrt(z + b) * u) < 1e-6 * abs(sheet)
            poles.extend(z[same & (z.imag > 0)])
    return np.asarray(poles, complex)


def _column_seeds(water, w, upper):
    """Start determinant refinement near standing waves of a rigid-bottom column."""
    # C = cosh(qH) vanishes when qH = i(n+1/2)pi. These are NOT modes of
    # the coupled system. Only converged, independently tested residues count.
    kw = w / water.sound_speed
    count = int(np.ceil(np.hypot(kw, upper) * water.depth / np.pi))
    if count > 100000:
        raise _GridLimit("Too many water-column seeds. Increase the nearest offset.")
    vertical = (np.arange(count) + 0.5) * np.pi / water.depth
    return np.sqrt(kw * kw - vertical * vertical + 0j)


def _checked_residue(green, root, delta, branch, slope):
    # Keep both differences on the same sheet, on land and at the seabed.
    if slope is not None:
        # Neither finite difference may straddle the branch cut.
        near = root - branch
        direction = slope + 1j
        near -= direction * np.maximum((near / direction).real, 0.0)
        delta = min(delta, 0.01 * min(abs(near)))
        if delta <= 10 * np.spacing(abs(root)):
            return None
    ds = delta * np.array([1.0, 0.5])
    c = 0.25j * root * ds * (green(root + ds) - green(root - ds))
    if not np.isfinite(c).all() or abs(c[0] - c[1]) > 0.001 * abs(c[1]):
        return None
    return c


def _interior_seeds(scale, height, right, upper, nearest):
    """Bounded starting points for rapidly decaying poles missed by winding.

    A nearby response zero can hide a pole in a winding cell. Probe the
    interior of the sheet as well as its edges. Spacing scales with inverse
    thickness and the height is limited by decay at the nearest receiver.
    The sample caps bound the cost independently of the physical units.
    """
    width = min(right, max(0.85 * scale, 8 / height))
    top = min(upper, 9 / nearest)
    nx = min(96, max(6, int(np.ceil(2 * width * height / 0.72))))
    ny = min(150, max(6, int(np.ceil(top * height / 1.12))))
    x = width * ((np.arange(nx) + 0.5) * 2 / nx - 1)
    y = top * ((np.arange(ny) + 0.5) / ny)
    return (x[None, :] + 1j * y[:, None]).ravel()


def _thin_stack_seeds(green, branch, slope, right, upper):
    """Search both solid-wavelength and finite-layer scales in a thin stack.

    A grid spanning 1/thickness may entirely miss a pole near a solid
    branch point. Probe logarithmic heights along the cuts. The Newton
    step scales with each candidate, not with the width of the search.
    A start is never evidence of a pole. The response ratio and the
    two independent residue estimates below must still pass.
    """
    scale = abs(branch[1])
    y = np.geomspace(min(1e-3 * scale, upper / 100), upper, 96)
    x = np.linspace(-2 * scale, 2 * scale, 21)
    z = (x[None, :] + (slope + 1j) * y[:, None]).ravel()
    with np.errstate(all="ignore"):
        for _ in range(32):
            checkpoint()
            step = abs(z) * 1e-6
            correction = (
                2 * step / green(z) / (1 / green(z + step) - 1 / green(z - step))
            )
            z -= correction
            valid = (
                np.isfinite(z) & (z.imag > 0) & (z.imag < upper) & (abs(z.real) < right)
            )
            z = z[valid]
            if not z.size or np.all(abs(correction[valid]) <= 1e-12 * abs(z)):
                break
        if not z.size:
            return z
        return z[abs(green(z + abs(z) * 1e-6) / green(z)) < 0.01]


def _residues(green, candidates, k, found, r, branch, slope, step=None):
    extra = np.zeros_like(r, complex)
    for root in candidates:
        delta = abs(root) * 1e-6 if step is None else step
        if (
            k.size and min(np.min(abs(root - k)), np.min(abs(root + k))) < 4 * delta
        ) or any(abs(root - y) < 4 * delta for y in found):
            continue
        c = _checked_residue(green, root, delta, branch, slope)
        if c is not None:
            found.append(root)
            extra += c[1] * hankel1(0, root * r)
    return extra


def _other_poles(profile, w, r, damping, k, slope, total, base, rtol):
    """Locate additional simple poles on the deformed sheet of a stack.

    Candidate winding cells and near-real seeds are only a search heuristic.
    Keep the reconstruction check independent of the search.
    """
    branch = w / np.array(complex_speeds(profile.halfspace, damping))

    def green(z, determinant=False):
        if slope is None:
            return _response(profile, w, z, damping, determinant=determinant)
        try:
            return _response(
                profile,
                w,
                z,
                damping,
                _sheet(z, branch, slope),
                determinant=determinant,
            )
        except np.linalg.LinAlgError:
            z = z + 1e-12 * scale * (1 + 1j)
            return _response(
                profile,
                w,
                z,
                damping,
                _sheet(z, branch, slope),
                determinant=determinant,
            )

    scale = w / profile.vs_min
    h, length = _search_lengths(profile, scale)
    right = max(1.45 * scale, 6 / length)
    upper = min(18 / min(r), max(2 * scale, 220 / length))
    found = []
    extra = np.zeros_like(r, complex)
    # Recheck the near-axis strip at finer spacing. A weak pole can
    # share a coarse cell with a zero and then have no net winding.
    if slope is not None and abs(branch[1]) * h < 0.1:
        z = _thin_stack_seeds(green, branch, slope, right, upper)
        extra += _residues(green, z, k, found, r, branch, slope)
        if _relative(total - base - extra, total) < rtol / 10:
            return extra
    for grid, (desired, top, width) in enumerate(
        (
            (min(0.04 * scale, 0.17 / h), upper, right),
            (min(0.025 * scale, 0.11 / h), upper, right),
            (
                min(0.004 * scale, 0.04 / h),
                min(upper, max(0.42 * scale, 2.8 / h)),
                min(right, max(1.5 * scale, 3 / h)),
            ),
            (0.055 / h, min(upper, 35 / h), min(right, max(1.25 * scale, 8 / h))),
            (0.075 / h, min(upper, 12 / min(r)), right),
            (0.075 / h, min(upper, 14 / min(r)), 1.5 * right),
            (0.0, upper, right),
        )
    ):
        if grid >= 4 and _relative(total - base - extra, total) <= rtol:
            break
        if grid == 6:
            # Only unresolved rows pay for this pass. Use the same sheet,
            # Newton refinement, two-step residue and duplicate checks.
            z = _interior_seeds(scale, h, right, upper, min(r))
            step = max(0.72 / h, right / 600, upper / 480)
        else:
            step = max(desired, width / 600, top / 480) * {
                1: 0.73,
                4: 0.55,
                5: 0.46,
            }.get(grid, 1.0)
            xs = np.arange(-width + 0.37 * step, width, step)
            ys = np.arange(0.00001 * step, top + step, step)
            z = xs[None, :] + 1j * ys[:, None]
            values = np.empty_like(z)
            for i in range(0, len(z), 12):
                checkpoint()
                values[i : i + 12] = green(
                    z[i : i + 12].ravel(), determinant=grid in (0, 3, 4, 5)
                ).reshape(z[i : i + 12].shape)
            with np.errstate(all="ignore"):
                a = np.angle(values[:, 1:] / values[:, :-1])
                b = np.angle(values[1:] / values[:-1])
                winding = a[:-1] + b[:, 1:] - a[1:] - b[:, :-1]
                sign = 1 if grid in (0, 3, 4, 5) else -1
                seeds = (z[:-1, :-1] + step * (1 + 1j) / 2)[sign * winding > 5]
                z = np.r_[seeds, xs[xs > 0] + 1j * step * 0.6]
                if profile.water is not None and grid == 0:
                    z = np.r_[z, _column_seeds(profile.water, w, upper)]
                if slope is not None and grid in (1, 2):
                    # Near either cut a winding cell may span different sheets.
                    for point in branch:
                        line = point + (slope + 1j) * ys[1:]
                        z = np.r_[z, line - step * 0.35, line + step * 0.35]
        with np.errstate(all="ignore"):
            delta = 1e-6 * scale if grid < 5 else 2e-6 * max(scale, 1 / length)
            for _ in range(20):
                if grid in (0, 3, 4, 5, 6):
                    inv = green(z, True)
                    deriv = (green(z + delta, True) - green(z - delta, True)) / (
                        2 * delta
                    )
                else:
                    inv = 1 / green(z)
                    deriv = (1 / green(z + delta) - 1 / green(z - delta)) / (2 * delta)
                dz = inv / deriv
                dz[abs(dz) < 1e-11 * scale] = 0
                z -= dz / np.maximum(1, abs(dz) / (10 * step))
                z = z[
                    np.isfinite(z)
                    & (z.imag > 0)
                    & (z.imag < upper)
                    & (abs(z.real) < max(right, width))
                ]
                if not z.size:
                    break
            if grid == 0 and slope is not None:
                z = np.r_[z, _near_cut_seeds(profile, w, damping, branch, slope)]
            if not z.size:
                continue
            z = z[abs(green(z + delta) / green(z)) < 0.02]
        extra += _residues(green, z, k, found, r, branch, slope, delta)
        if _relative(total - base - extra, total) < rtol / 10:
            break
    return extra


@dataclass
class WavefieldComparison:
    """Selected complex responses in m/N. Only the guided sum is limited."""

    modes_used: np.ndarray
    rayleigh: np.ndarray | None
    rayleigh_plus_branches: np.ndarray | None
    direct: np.ndarray
    omitted_rayleigh: np.ndarray | None
    scholte: np.ndarray | None = None
    omitted_scholte: np.ndarray | None = None
    scholte_plus_branches: np.ndarray | None = None

    @property
    def guided(self):
        return self.rayleigh if self.scholte is None else self.scholte

    @property
    def guided_plus_branches(self):
        return (
            self.rayleigh_plus_branches
            if self.scholte is None
            else self.scholte_plus_branches
        )


@dataclass
class WavefieldDecomposition:
    """Complex vertical displacement in m/N, ordered as frequency x offset.

    guided_modes[i] is mode x offset, paired with wavenumbers[i] (1/m).
    p and sv are None for the real/imaginary-axis elastic formulation.
    additional_poles is signed. It includes minus the guided residues
    carried by the cuts. crossed_guided_indices[i] lists their zero-based
    indices in guided_modes[i]. Inspect receiver_accepted before use.
    """

    frequency: np.ndarray
    offsets: np.ndarray
    wavenumbers: tuple
    rayleigh_modes: tuple
    p: np.ndarray | None
    sv: np.ndarray | None
    branch_sum: np.ndarray
    additional_poles: np.ndarray
    total: np.ndarray
    closure_error: np.ndarray
    quadrature_error: np.ndarray
    accepted: np.ndarray
    contour: str
    receiver_closure_error: np.ndarray
    receiver_quadrature_error: np.ndarray
    receiver_accepted: np.ndarray
    retried: np.ndarray
    scholte_modes: tuple | None = None
    water_depth_m: float | None = None
    crossed_guided_indices: tuple = ()

    @property
    def guided_modes(self):
        """Trapped modes in descending real wavenumber order at each frequency."""
        return self.rayleigh_modes if self.scholte_modes is None else self.scholte_modes

    @property
    def guided(self):
        """Coherent modal sum on land or at the seabed."""
        return np.stack([m.sum(axis=0) for m in self.guided_modes])

    @property
    def scholte(self):
        """Coherent sum of resolved water-loaded guided modes, or None on land."""
        return None if self.scholte_modes is None else self.guided

    def compare_wavefields(self, n_modes=None):
        """Return the guided sum, guided sum plus branches and direct solution.

        Use at most n_modes in descending real-wavenumber order per frequency.
        None retains all resolved modes. Neither the direct integral nor the
        diagnostics are recomputed or truncated. Check receiver_accepted first.
        """
        if n_modes is not None and (
            isinstance(n_modes, (bool, np.bool_))
            or not isinstance(n_modes, (int, np.integer))
            or n_modes < 1
        ):
            raise ValueError("n_modes must be a positive integer or None")
        parts = [m[:n_modes] for m in self.guided_modes]
        selected = np.stack([m.sum(axis=0) for m in parts])
        counts = np.array([len(m) for m in parts])
        if self.scholte_modes is not None:
            return WavefieldComparison(
                counts,
                None,
                None,
                self.total,
                None,
                selected,
                self.guided - selected,
                selected + self.branch_sum,
            )
        return WavefieldComparison(
            counts,
            selected,
            selected + self.branch_sum,
            self.total,
            self.rayleigh - selected,
        )

    @property
    def rayleigh(self):
        """Coherent Rayleigh sum on land, or None with water."""
        return self.guided if self.scholte_modes is None else None

    @property
    def fundamental(self):
        """First resolved mode in descending real-wavenumber order."""
        return np.stack([m[0] for m in self.guided_modes])

    @property
    def reconstructed(self):
        return self.guided + self.branch_sum + self.additional_poles

    @property
    def residual(self):
        """Unassigned complex displacement, never assigned to P or SV."""
        return self.total - self.reconstructed


def _vector(values, name):
    raw = np.atleast_1d(np.asarray(values, dtype=object))
    if raw.ndim != 1 or not raw.size:
        raise ValueError(f"{name} must contain positive finite values in one dimension")
    if any(
        isinstance(v, (bool, np.bool_))
        or not isinstance(v, (int, float, np.integer, np.floating))
        for v in raw
    ):
        raise ValueError(f"{name} must be real numbers without booleans")
    # Own the axes. Reusing a survey buffer must never relabel a completed result.
    x = raw.astype(float)
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x) & (x > 0)):
        raise ValueError(f"{name} must contain positive finite values in one dimension")
    return x


def _ratios(error, reference):
    scale = np.maximum(abs(reference), max(1e-12 * abs(reference).max(), 1e-300))
    return abs(error) / scale


def _relative(error, reference):
    return float(np.max(_ratios(error, reference)))


def _crossed_modes(profile, w, k, damping, contour):
    """Mask guided poles already carried by the selected branch integrals."""
    crossed = np.zeros(len(k), dtype=bool)
    if contour == "elastic" or not (profile.layers or profile.water is not None):
        return crossed
    branch = w / np.array(complex_speeds(profile.halfspace, damping))
    slope = 0.0 if contour == "vertical" else 0.5
    for b, root in zip(branch, _sheet(k, branch, slope)):
        physical = _vsqrt(k * k - b * b)
        crossed |= abs(root + physical) < abs(root - physical)
    return crossed


def _one(profile, f, r, damping, contour, rtol):
    profile = _trim_halfspace(profile.at_frequency(f, damping), damping)
    w = 2 * np.pi * f
    slope = 0.0 if contour == "vertical" else 0.5
    if profile.layers or profile.water is not None:
        k = _modes(profile, f, damping)
        modes = _rayleigh(profile, w, k, r, damping)
        extra = np.zeros_like(r, complex)
    else:
        k, modes, extra = _halfspace_poles(profile, w, r, damping, slope)
    if contour == "elastic":
        extra = np.zeros_like(r, complex)
    total = _direct(profile, w, r, damping, 14)
    for order in (24, 40, 64):
        finer = _direct(profile, w, r, damping, order)
        direct_err = _ratios(finer - total, finer)
        total = finer
        if direct_err.max() < rtol / 5:
            break
    previous = None
    orders = (16, 32, 64, 128, 256, 512, 1024)
    if contour != "elastic" and profile.layers:
        orders += (2048, 4096, 6144)
    for order in orders:
        checkpoint()
        if contour == "elastic":
            parts = _elastic(profile, w, r, order)
        else:
            parts = _cuts(profile, w, r, damping, order, slope)
        if previous is not None:
            part_errors = [_ratios(x - y, total) for x, y in zip(parts, previous)]
            change = np.maximum.reduce(part_errors)
            if change.max() < rtol / 5:
                break
        previous = parts
    # Trapped poles are computed on the physical sheet. A deformed cut
    # may cross one of them. In that case the cut already carries its
    # contribution. Retain the physical modes for comparison between
    # paths and count the crossed residues with a minus sign (Wu et al.,
    # 2025, Section 2.1, Fig. 1). No fitted correction from the total.
    crossed = _crossed_modes(profile, w, k, damping, contour)
    transfer = -modes[crossed].sum(axis=0)
    base = modes.sum(0) + sum(parts) + transfer
    if (profile.layers or profile.water is not None) and _relative(
        total - base, total
    ) > rtol / 5:
        if contour == "elastic":
            extra, poles = _elastic_poles(profile, w, r, k, total, base, rtol)
            if max(change.max(), _relative(total - base - extra, total)) > rtol / 5:
                imag, imag_error = _adaptive_imaginary(
                    profile, w, r, total, rtol, poles
                )
                parts = (parts[0], imag)
                change = np.maximum(part_errors[0], imag_error)
                base = modes.sum(0) + sum(parts)
        else:
            extra = _other_poles(
                profile, w, r, damping, k[~crossed], slope, total, base, rtol
            )
    if not all(np.isfinite(a).all() for a in [*parts, modes, total, extra]):
        raise DecompositionError(f"Nonfinite response at {f:g} Hz")
    extra = extra + transfer
    residual = total - (modes.sum(0) + sum(parts) + extra)
    return (
        k,
        modes,
        *parts,
        extra,
        total,
        _ratios(residual, total),
        np.maximum(direct_err, change),
    )


def _checked_row(profile, f, r, damping, contour, rtol, retry):
    """Retry unresolved offsets in smaller distance bands, preserving order."""

    def run(x):
        return _one(profile, f, x, damping, contour, rtol)

    retried = np.zeros(r.size, dtype=bool)
    try:
        row = run(r)
    except _GridLimit:
        if not retry or np.min(r) == np.max(r):
            raise
        row = None
    if row is None:
        todo = np.arange(r.size)
    else:
        todo = np.flatnonzero(np.maximum(row[-1], row[-2]) > rtol)
        if not retry or not todo.size or np.min(r) == np.max(r):
            return (*row, retried)
    # Split unique offsets and broadcast duplicates from the same calculation.
    unique = np.unique(r[todo])
    bands = np.array_split(unique, min(4, len(unique)))
    while bands:
        checkpoint()
        band = bands.pop()
        idx = todo[np.isin(r[todo], band)]
        try:
            result = run(band)
        except _GridLimit:
            if len(band) == 1:
                raise
            bands.extend(np.array_split(band, 2))
            continue
        inverse = np.searchsorted(band, r[idx])
        if row is None:
            row = (
                result[0],
                *(np.empty((*a.shape[:-1], r.size), dtype=a.dtype) for a in result[1:]),
            )
        if not np.array_equal(row[0], result[0]):
            raise DecompositionError("Modal poles changed during offset retry")
        retried[idx] = True
        for dst, src in zip(row[1:], result[1:]):
            dst[..., idx] = src[..., inverse]
    return (*row, retried)


@controlled
def decompose_wavefield(
    profile,
    frequencies,
    offsets,
    *,
    damping=0.0,
    contour="inclined",
    rtol=1e-4,
    strict=True,
    retry=True,
    control=None,
):
    """Separate vertical ground or seabed motion from a vertical force there (m/N).

    Supply a SeabedProfile, frequencies in Hz and positive offsets in m.
    Scalar and 1-D inputs preserve order and duplicate entries. Time convention
    exp(-i omega t). Per-material damping overrides the scalar fallback.
    The selected material model is resolved at each frequency.

    'inclined' follows the P and SV cuts k_j + (0.5+i)t. 'vertical' uses
    k_j + it. The allocation of additional poles depends on that choice.
    'elastic' uses the combined branch integrals in Tokimatsu & Tamura
    (1995), eq. 15, for lossless models. It returns no separate P/SV terms.

    The returned WavefieldDecomposition includes an independent total.
    A row passes when peak relative reconstruction error and quadrature
    change are both <= rtol. strict=False permits inspection of failed
    rows with a warning. It never turns a failed check into a valid split.
    retry=True repeats unresolved receivers in smaller distance bands.
    receiver_accepted is frequency x offset. The full solution always uses
    all modes. Use result.compare_wavefields(n_modes=5) for a partial sum.
    Additional layered poles are searched numerically. Neither convergence
    nor recovery of every mode is guaranteed. With water, use guided or
    scholte for the trapped sum. The solid P and SV branch terms and any
    additional poles include fluid loading. None is a water-only trace.
    No source or receiver inside the water or below the bed is implied.
    """
    f = _vector(frequencies, "frequencies")
    r = _vector(offsets, "offsets")
    if contour not in ("inclined", "vertical", "elastic"):
        raise ValueError("contour must be inclined, vertical or elastic")
    strict = _boolean(strict, "strict")
    retry = _boolean(retry, "retry")
    damping = _damping_ratio(damping)
    rtol = _real_scalar(rtol, "rtol")
    if not 0 < rtol < 1:
        raise ValueError("rtol must be between 0 and 1")
    if contour == "elastic" and profile.max_damping(damping) > 0:
        raise ValueError("The elastic contour requires zero material damping")
    cache = {}
    for hz in np.unique(f):
        checkpoint("decompose_frequency", frequency=float(hz))
        try:
            cache[hz] = _checked_row(profile, hz, r, damping, contour, rtol, retry)
        except np.linalg.LinAlgError as exc:
            raise DecompositionError(
                f"Singular integration point at {hz:g} Hz"
            ) from exc
    k, modes, a, b, extra, total, err, delta, retried = zip(*(cache[x] for x in f))
    a, b = np.stack(a), np.stack(b)
    err, delta = np.stack(err), np.stack(delta)
    receiver_passed = (err <= rtol) & (delta <= rtol)
    error, change = err.max(axis=1), delta.max(axis=1)
    passed = (error <= rtol) & (change <= rtol)
    if not passed.all():
        i = np.flatnonzero(~passed)[0]
        j = np.argmax(np.maximum(err[i], delta[i]))
        message = (
            f"Unresolved wavefield at {f[i]:g} Hz, {r[j]:g} m "
            f"(receiver closure {err[i, j]:.3g}, "
            f"quadrature {delta[i, j]:.3g}). Check receiver_accepted before interpreting terms."
        )
        if strict:
            raise DecompositionError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    p, sv = (None, None) if contour == "elastic" else (a, b)
    wet = profile.water is not None
    indices = {}
    for hz, row in cache.items():
        resolved = _trim_halfspace(profile.at_frequency(hz, damping), damping)
        mask = _crossed_modes(resolved, 2 * np.pi * hz, row[0], damping, contour)
        indices[hz] = tuple(int(j) for j in np.flatnonzero(mask))
    return WavefieldDecomposition(
        f,
        r,
        k,
        () if wet else modes,
        p,
        sv,
        a + b,
        np.stack(extra),
        np.stack(total),
        error,
        change,
        passed,
        contour,
        err,
        delta,
        receiver_passed,
        np.stack(retried),
        modes if wet else None,
        profile.water.depth if wet else None,
        tuple(indices[x] for x in f),
    )
