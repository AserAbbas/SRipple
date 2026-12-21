# SPDX-License-Identifier: GPL-3.0-or-later
"""Frequency-wavenumber response for points inside a solid or water layer.

Coordinates, derivation, source units and limitations are in DEPTH.md.
Time factor exp(-i omega t), z positive down from the top of the solid.
"""

from __future__ import annotations

import warnings
from copy import deepcopy
from functools import lru_cache, partial

import numpy as np
from scipy.special import hankel1e, hankel2e, jv

from . import exact as ex
from ._waveform_checks import convergence_scope
from .control import checkpoint
from .profile import complex_speeds
from .synthetics import SyntheticConvergenceError, _changes, _observe


def positions(profile, offsets, source_depth_m, receiver_depth_m, direction, components):
    """Validate one source and one depth per receiver, all in metres."""

    def real(x, name):
        from ._waveform_checks import real_coordinates

        a = real_coordinates(x, name)
        if not np.isfinite(a).all():
            raise ValueError(name + " must contain finite numbers in metres.")
        return a.astype(float)

    r = real(offsets, "offsets")
    r = np.atleast_1d(r)
    if r.ndim != 1 or not len(r):
        raise ValueError("Supply a nonempty line of horizontal offsets in metres.")
    if np.any(r < 0) and direction != "radial":
        raise ValueError("Use nonnegative horizontal distances for this force direction.")
    zs = real(source_depth_m, "source_depth_m")
    if zs.ndim:
        raise ValueError("source_depth_m must be one number per shot.")
    zs = float(zs)
    z = real(receiver_depth_m, "receiver_depth_m")
    if not z.ndim:
        z = np.full(r.shape, float(z))
    if z.shape != r.shape:
        raise ValueError("Supply one receiver depth or one value for each offset.")
    if np.any((r == 0) & (z == zs)):
        raise ValueError(
            "A receiver coincides with the source. Change its depth or horizontal offset."
        )
    _validate_medium(profile, zs, z, direction, components)
    return r, zs, z


def _validate_medium(profile, zs, z, direction, components):
    """Check source and sensor compatibility with the solid and water."""
    if min(zs, z.min()) < 0:
        if not profile.water:
            raise ValueError("Negative depth requires water. Use zero for the ground surface.")
        if min(zs, z.min()) <= -profile.water.depth:
            raise ValueError(
                f"Water depths must lie strictly below the water surface at z = {-profile.water.depth:g} m."
            )
    if zs < 0 and direction == "transverse":
        raise ValueError(
            "A transverse water force gives no in-line acoustic signal. Use vertical or radial."
        )
    if direction == "monopole" and zs >= 0:
        raise ValueError("An acoustic monopole requires a negative source_depth_m inside water.")
    if np.any(z < 0) and set(components) != {"p"}:
        raise ValueError(
            "Suspended hydrophones measure 'p'. Use a separate call for solid receivers."
        )
    if "p" in components and (not profile.water or np.any(z > 0)):
        raise ValueError(
            "Acoustic pressure requires water and a receiver in the water or at the seabed."
        )


def _halfspace(mat, k, w, damping):
    # Outgoing traction/displacement, Jiang et al. (2025), Eq. 5.
    # Complex contour extension of the rationalized form in synthetics.py.
    vp, vs = complex_speeds(mat, damping)
    a, b, q = (w / vp) ** 2, (w / vs) ** 2, k * k
    p, s = ex._vsqrt(q - a), ex._vsqrt(q - b)
    prod = p * s
    d = prod - q
    far = np.abs(q) > 2 * max(abs(a), abs(b))
    d[far] = (a * b - (a + b) * q[far]) / (prod[far] + q[far])
    t = mat.density * w * w / d
    h = mat.density * vs**2
    Z = np.empty((len(k), 2, 2), complex)
    Z[:, 0, 0], Z[:, 1, 1] = t * p, t * s
    Z[:, 0, 1] = 1j * k * (2 * h + t)
    Z[:, 1, 0] = -Z[:, 0, 1]
    return Z, -h * s


def _advance(mat, h, Z, sh, k, w, damping, need_map):
    # Reflection at the distal face, then a round trip in one layer.
    # See Kennett & Kerry (1979). All phases reference the launching face.
    vp, vs = complex_speeds(mat, damping)
    down, up, p, s = ex._wave_bases(k, w, vp, vs, mat.density)
    Ud, Td, Uu, Tu = down[:, :2], down[:, 2:], up[:, :2], up[:, 2:]
    E = np.column_stack((np.exp(-p * h), np.exp(-s * h)))
    change = ex._layer_coordinates(k, w, vp, vs, mat.density, h, down, up, p, s, E)
    R = np.linalg.solve(Tu - Z @ Uu, Z @ Ud - Td)
    Rt = ex._round_trip(R, E, change)
    top = Ud + Uu @ Rt
    # Invert the two columns once for traction and receiver recovery.
    det = top[:, 0, 0] * top[:, 1, 1] - top[:, 0, 1] * top[:, 1, 0]
    # Adjugate of each 2x2 matrix, transposing the reversed diagonals.
    inv = top[:, ::-1, ::-1].swapaxes(1, 2).copy()
    inv[:, 0, 1] *= -1
    inv[:, 1, 0] *= -1
    inv /= det[:, None, None]
    Znew = (Td + Tu @ Rt) @ inv
    transfer = ex._transmit(Ud + Uu @ R, E, change) @ inv if need_map else None
    sht = None
    if sh is not None:
        b = mat.density * vs**2 * s
        rb = (b + sh) / (b - sh)
        rt = rb * E[:, 1] ** 2
        if need_map:
            sht = (1 + rb) * E[:, 1] / (1 + rt)
        sh = b * (rt - 1) / (1 + rt)
    return Znew, sh, transfer, sht


def _water(profile, k, w, zs, direction):
    # Pressure release at y=0, y=z+H. The solution is split into the
    # seabed-motion term and a rigid-bed Green function for a fluid source.
    wat = profile.water
    H = wat.depth
    nu = ex._vsqrt(k * k - (w / wat.sound_speed) ** 2 + 0j)
    den = 1 + np.exp(-2 * nu * H)

    def ratio(y):
        return -np.expm1(-2 * nu * y) * np.exp(-nu * (H - y)) / den

    def c(y):
        return 1 + np.exp(-2 * nu * y)

    def s(y):
        return -np.expm1(-2 * nu * y)

    def stiffness(z):
        return wat.density * w * w * ratio(H + z) / nu

    def incident(z):
        if zs >= 0:
            return 0.0
        # G'' - nu^2 G = delta(y-ys). A vertical force gives -dG/dys,
        # a longitudinal force i*k*G, a unit volume rate i*w*rho*G.
        a, b = H + min(zs, z), -max(zs, z)
        factor = 0.5 * np.exp(-nu * abs(zs - z)) / den
        if direction == "vertical":
            value = factor * c(a) * c(b) if z >= zs else -factor * s(a) * s(b)
            # Average the two limits at the dipole plane. Their difference
            # transforms to a contact distribution at the excluded point.
            return value - 0.5 if z == zs else value
        scale = k if direction == "radial" else w * wat.density
        return -1j * scale * factor * s(a) * c(b) / nu

    return stiffness, incident


def _field(profile, k, w, damping, zs, depths, direction, need_sh):
    """Solve once at the force plane. Reuse the two sweeps at all receivers."""
    source = max(0.0, zs)
    boundary = np.cumsum([m.thickness for m in profile.layers])
    materials = (*profile.layers, profile.halfspace)
    nodes = np.unique(np.r_[0.0, boundary, source, np.maximum(depths, 0.0)])
    j = int(np.searchsorted(nodes, source))
    receivers = set(np.maximum(depths, 0.0))
    lower, sl = _halfspace(profile.halfspace, k, w, damping)
    upper = np.zeros_like(lower)
    su = np.zeros(len(k), complex) if need_sh else None
    if not need_sh:
        sl = None
    if profile.water:
        stiffness, incident = _water(profile, k, w, zs, direction)
        upper[:, 1, 1] = stiffness(0.0)

    # Mirror z for the upper stack. The displacement transform is
    # D=diag(1,-1), traction transforms by -D (normal reverses).
    def sweep(seq, Z, sh, bound):
        maps = []
        for i in seq:
            a, b = nodes[i : i + 2]
            material = materials[np.searchsorted(boundary, a, side="right")]
            distal = b if i >= j else a
            need = distal <= bound if i >= j else distal >= bound
            Z, sh, T, ts = _advance(material, b - a, Z, sh, k, w, damping, need)
            if need:
                maps.append((distal, T, ts))
        return Z, sh, maps

    lower, sl, below = sweep(range(len(nodes) - 2, j - 1, -1), lower, sl, max(receivers))
    upper, su, above = sweep(range(j), upper, su, min(receivers))
    D = np.array([1.0, -1.0])
    # Continuity of u, jump in t = -F. No incoming field at infinity.
    F = np.zeros((len(k), 2, 1), complex)
    if zs < 0:
        F[:, 1, 0] = -incident(0.0)
    else:
        F[:, int(direction == "vertical"), 0] = -1.0
    U = np.linalg.solve(lower + upper * D[:, None] * D[None, :], F)
    V = -1 / (sl + su) if need_sh else None
    fields = {source: (U[..., 0], V)}
    for maps, flip in ((below, False), (above, True)):
        u = U * D[:, None] if flip else U
        v = V
        for depth, T, ts in reversed(maps):
            u = T @ u
            if need_sh:
                v = ts * v
            if depth in receivers:
                fields[depth] = (u[..., 0] * D if flip else u[..., 0], v)
    for z in depths:
        u, v = fields[max(z, 0.0)]
        pressure = stiffness(z) * u[:, 1] + incident(z) if profile.water and z <= 0 else None
        yield u[:, 0], u[:, 1], v, pressure


@lru_cache(maxsize=6)
def _legendre(order):
    return np.polynomial.legendre.leggauss(order)


def _gauss(edges, order):
    x, y = _legendre(order)
    h = np.diff(edges)[:, None] / 2
    return (edges[:-1, None] + h * (x + 1)).ravel(), (h * y).ravel()


def _cylindrical(x, path):
    """Orders zero and one on the central path and the two rotated tails."""
    if path == 0:
        return jv(0, x), jv(1, x)
    # scipy.special.hankel1e and hankel2e remove exp(+ix) and exp(-ix)
    # respectively. Restore that factor on the decaying side only. Some
    # unscaled AMOS builds return nonfinite values far into this tail.
    scaled, sign = (hankel1e, 1j) if path == 1 else (hankel2e, -1j)
    with np.errstate(under="ignore"):
        factor = np.exp(sign * x)
        live = factor != 0
        # Avoid even evaluating the special function after underflow.
        # A genuine nonfinite result on the live path still fails in _integrate.
        if live.all():
            return scaled(0, x) * factor, scaled(1, x) * factor
        arg, weight = x[live], factor[live]
        b0, b1 = np.zeros_like(factor), np.zeros_like(factor)
        b0[live], b1[live] = scaled(0, arg) * weight, scaled(1, arg) * weight
        return b0, b1


def _angular(q, r, path, field, components, direction):
    # DLMF 10.6, 10.9. Project longitudinal and SH motion onto the
    # survey line. Analytic Bessel limits apply on the borehole axis.
    x = q[:, None] * r
    b0, b1 = _cylindrical(x, path)
    gx, gz, sh, p = field
    horizontal = direction in ("radial", "transverse") and any(
        c in ("ux", "exx", "ut") for c in components
    )
    if horizontal and sh is None:
        # An acoustic horizontal dipole excites P-SV only. Its projection
        # still has the longitudinal cos² weight, including on the axis.
        sh = np.zeros_like(gx)
    if horizontal or "exx" in components:
        # The regular J1(x)/x series is valid on the central path only.
        # Each rotated tail has a singular Hankel term (DLMF 10.7.7).
        # Their nonzero arguments must retain it until the paths are summed.
        small = (path == 0) & (abs(x) < 1.0e-3)
        H = np.empty_like(x)
        np.divide(b1, x, out=H, where=~small)
        t = x[small]
        H[small] = 0.5 - t * t / 16 + t**4 / 384
        if horizontal and "exx" in components:
            dH = np.empty_like(x)
            np.divide(b0 - 2 * H, x, out=dH, where=~small)
            dH[small] = -t / 8 + t**3 / 96 - t**5 / 3072
    for component in components:
        if component in ("uz", "p"):
            yield (gz if component == "uz" else p)[:, None] * (
                1j * b1 if direction == "radial" else b0
            )
        elif component == "ut":
            yield gx[:, None] * H + sh[:, None] * (b0 - H)
        elif direction == "radial":
            if component == "ux":
                yield gx[:, None] * (b0 - H) + sh[:, None] * H
            else:
                yield q[:, None] * (-gx[:, None] * (b1 + dH) + sh[:, None] * dH)
        elif component == "ux":
            yield 1j * gx[:, None] * b1
        else:
            yield (1j * q * gx)[:, None] * (b0 - H)


def _tail_quadrature(sizes, cutoff, extent, previous_extent, order):
    """Scale the evanescent tail by the closest source–receiver separation."""
    lo = min(cutoff, 4 / sizes.max())
    hi = extent / sizes.min()
    if not np.isfinite(hi / lo) or lo <= 0:
        raise ValueError("Source/receiver separation is outside the supported numerical range.")
    # Only integrate the newly added strip for a range check. Preserve
    # the previous quadrature exactly instead of evaluating it again.
    edges = [previous_extent / sizes.min(), hi] if previous_extent else [0.0, min(lo, hi)]
    while edges[-1] < hi:
        edges.append(min(edges[-1] * 2, hi))
    return _gauss(np.asarray(edges), order)


def _integrate(
    profile,
    f,
    r,
    zs,
    z,
    direction,
    components,
    damping,
    order,
    panels,
    extent,
    budget,
    previous_extent=0.0,
):
    w = 2 * np.pi * f
    scale = w / min(profile.vs_min, profile.water.sound_speed if profile.water else np.inf)
    cutoff = 2.4 * scale
    radial = direction == "radial"
    need_sh = zs >= 0 and (
        "ut" in components or (radial and any(c in components for c in ("ux", "exx")))
    )
    out = np.zeros((len(components), len(r)), complex)
    cost = 0

    def add(q, weight, path, mask):
        nonlocal cost
        cost += len(q)
        if cost > budget:
            raise SyntheticConvergenceError(
                f"Depth calculation exceeds max_samples at {f:g} Hz. "
                "Increase the budget or split widely separated receivers."
            )
        depths = np.unique(z[mask])
        groups = [np.flatnonzero(mask & (z == depth)) for depth in depths]
        block = max(8, min(3072, 100000 // (len(depths) + len(profile.layers) + len(r))))
        for start in range(0, len(q), block):
            k = q[start : start + block]
            checkpoint("wavenumber_chunk", frequency=float(f), samples=len(k))
            factor = k * weight[start : start + block] / (2 * np.pi)
            for idx, fields in zip(
                groups, _field(profile, k, w, damping, zs, depths, direction, need_sh)
            ):
                for i, val in enumerate(_angular(k, r[idx], path, fields, components, direction)):
                    out[i, idx] += factor @ val

    # Smooth deformation below outgoing poles for exp(-i wt). Limit
    # |Im(k)*r| so that complex J functions remain well conditioned.
    if not previous_extent:
        if order * panels > budget:
            raise SyntheticConvergenceError(
                "Depth integration grid exceeds max_samples. Reduce the geometry range or increase max_samples."
            )
        t, weights = _gauss(np.linspace(0, 1, panels + 1), order)
        bend = min(0.14 * cutoff, 3 / max(float(r.max()), 1.0e-30))
        q = cutoff * t - 1j * bend * np.sin(np.pi * t)
        jac = cutoff - 1j * np.pi * bend * np.cos(np.pi * t)
        add(q, weights * jac, 0, np.ones(len(r), bool))
    # J = (H1+H2)/2. Rotate the two evanescent tails in opposite
    # directions, avoiding an arbitrary real-axis truncation at equal depth.
    # Near the vertical axis the real tail already decays with separation.
    dz = abs(z - zs)
    for mask, paths in [(r <= dz, (0,)), (r > dz, (1, 2))]:
        if not mask.any():
            continue
        sizes = np.maximum(r, dz)[mask]
        steps, weight = _tail_quadrature(sizes, cutoff, extent, previous_extent, order)
        for path in paths:
            slope = (1.0, 1 + 0.85j, 1 - 0.85j)[path]
            add(cutoff + slope * steps, weight * slope / len(paths), path, mask)
    if not np.isfinite(out).all():
        raise SyntheticConvergenceError(
            f"Nonfinite integral at {f:g} Hz. Check depths, material contrasts and sampling."
        )
    return out, cost


def _refine_frequency(
    integrate,
    f,
    panels,
    side,
    components,
    observables,
    physical,
    rtol,
    max_refine,
    max_samples,
    receiver_floor,
):
    """Check spacing then range, with one shared sample budget per frequency."""
    history = {}
    count = 0

    def evaluate(order, panels, extent, previous_extent=0.0, base=None):
        nonlocal count
        a, n = integrate(order, panels, extent, max_samples - count, previous_extent)
        count += n
        v = a * side if base is None else base + a * side
        return v, _observe(v, components, f, observables)

    extent = max(34.0, -np.log(rtol) + 24.0)
    order = 12
    v, last = evaluate(order, panels, extent)
    for level in range(int(max_refine)):
        if level == 0:
            order = 20
        else:
            panels *= 2
            order = min(order + 4, 40)
        v, new = evaluate(order, panels, extent)
        err = max(_changes(new, last, history, "spacing", physical, receiver_floor).values())
        last = new
        if err < rtol:
            break
    for _ in range(int(max_refine)):
        prev = extent
        extent *= 1.5
        v, new = evaluate(order, panels, extent, prev, v)
        tail = max(_changes(new, last, history, "range", physical, receiver_floor).values())
        last = new
        if tail < rtol:
            break
    return v, err, tail, count, history, convergence_scope(observables, last)


def solve(
    profile,
    frequencies,
    signed,
    zs,
    z,
    direction,
    components,
    damping,
    rtol,
    max_refine,
    max_samples,
    observables,
    return_info,
    strict,
    receiver_floor,
    *,
    index_start=0,
    total_count=None,
):
    r = abs(signed)
    count_f = len(frequencies) if total_count is None else total_count
    side = np.where(signed < 0, -1.0, 1.0) if direction == "radial" else 1.0
    out = {c: np.empty((len(frequencies), len(r)), complex) for c in components}
    records, seen = [], {}
    for i, f in enumerate(frequencies):
        checkpoint(
            "synthetic_frequency_started", frequency=float(f), index=index_start + i, count=count_f
        )
        if f in seen:
            for c in components:
                out[c][i] = out[c][seen[f]]
            records.append(deepcopy(records[seen[f]]))
            checkpoint(
                "synthetic_frequency_finished",
                frequency=float(f),
                index=index_start + i,
                count=count_f,
            )
            continue
        seen[f] = i
        resolved = profile.at_frequency(f, damping)
        speed = min(resolved.vs_min, resolved.water.sound_speed if profile.water else np.inf)
        scale = 2 * np.pi * f / speed
        length = max(
            r.max(),
            z.max(),
            zs,
            sum(m.thickness for m in profile.layers),
            profile.water.depth if profile.water else 0.0,
        )
        initial = 0.35 * scale * length
        if not np.isfinite(initial) or initial > max_samples:
            raise SyntheticConvergenceError(
                "Depth or frequency requires too many samples. Check units or increase max_samples."
            )
        panels = max(5, int(np.ceil(initial)))
        # Bind the dispersive profile and frequency for both convergence checks.
        integrate = partial(_integrate, resolved, f, r, zs, z, direction, components, damping)
        v, err, tail, count, history, scope = _refine_frequency(
            integrate,
            f,
            panels,
            side,
            components,
            observables,
            r if observables is None else None,
            rtol,
            max_refine,
            max_samples,
            receiver_floor,
        )
        check = {
            **scope,
            "frequency": float(f),
            "source_depth_m": zs,
            "receiver_depth_m": z.tolist(),
            "source_direction": direction,
            "components": list(components),
            "step_converged": err < rtol,
            "range_converged": tail < rtol,
            "step_change": err,
            "range_change": tail,
            "n_k": count,
            "receiver_floor": receiver_floor,
            "convergence_drivers": history,
            "method": "two-sided impedance and deformed Fourier-Bessel integration",
        }
        if max(err, tail) >= rtol:
            msg = f"Depth response did not converge at {f:g} Hz. Inspect geometry or increase max_refine."
            if strict:
                raise SyntheticConvergenceError(msg, check)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        for j, c in enumerate(components):
            out[c][i] = v[j]
        records.append(check)
        checkpoint(
            "synthetic_frequency_finished", frequency=float(f), index=index_start + i, count=count_f
        )
    return (out, records) if return_info else out
