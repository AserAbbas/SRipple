# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional local correction of well-separated elastic seeds.

This is two-sided shifted inverse iteration for A r = lambda B r.
The dense elastic solve still supplies the mode count. A small residual alone
does not establish branch identity. Reject the entire frequency on doubt.
"""

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from .control import checkpoint


def _unit(x):
    size = np.linalg.norm(x)
    if not (np.isfinite(size) and size > 0):
        raise FloatingPointError("nonfinite iteration")
    return x / size


class _Fallback(Exception):
    """Reason a trial could not safely replace the full target spectrum."""


def _iterate(A, B, AH, BH, shift, r, l):
    # SuperLU orders the sparse columns internally. Reuse one factorization
    # for both the right iteration and its conjugate-transpose counterpart.
    try:
        lu = splu(A - shift * B)
    except RuntimeError as exc:
        raise _Fallback("singular_shift") from exc
    for _ in range(9):
        checkpoint()
        r = _unit(lu.solve(B @ r))
        l = _unit(lu.solve(BH @ l, trans="H"))
        ar, br = A @ r, B @ r
        al, bl = AH @ l, BH @ l
        den = np.vdot(l, br)
        if abs(den) <= 1e-9 * np.linalg.norm(br):
            raise _Fallback("ill_conditioned_pair")
        value = np.vdot(l, ar) / den
        if not np.isfinite(value):
            raise _Fallback("nonfinite_iteration")
        # Check both equations in the equilibrated basis. Pressure and
        # displacement may have very different physical scales.
        right = np.linalg.norm(ar - value * br)
        left = np.linalg.norm(al - value.conjugate() * bl)
        if right <= 2e-10 * (
            np.linalg.norm(ar) + abs(value) * np.linalg.norm(br)
        ) and left <= 2e-10 * (np.linalg.norm(al) + abs(value) * np.linalg.norm(bl)):
            return value, r, l
    raise _Fallback("residual_limit")


def _stage(A, B, predicted, R, L, equilibrate):
    As, Bs, dr, dc = equilibrate(A, B)
    As, Bs = csc_matrix(As), csc_matrix(Bs)
    AH, BH = As.getH(), Bs.getH()
    roots = np.empty_like(predicted, dtype=complex)
    right = np.empty(R.shape, complex)
    left = np.empty(L.shape, complex)
    for j, shift in enumerate(predicted):
        root, r, l = _iterate(As, Bs, AH, BH, shift, R[:, j] / dc, L[:, j] / dr)
        roots[j] = root
        right[:, j], left[:, j] = dc * r, dr * l
    return roots, right, left


def correct_target(A, B, seeds, predicted, R, L, gap, equilibrate, Ae, Be):
    """Return (candidate, first rejection reason, number of sparse stages).

    Retain the full elastic count and bounds from neighbouring roots, including
    excluded roots. For moderate isolated shifts use two short corrections on
    the same matrix path as dense continuation. Never relax a per-step limit.
    """
    k0, kp = np.sqrt(seeds), np.sqrt(predicted)
    if not np.isfinite(kp).all():
        return None, "nonfinite_prediction", 0
    if np.any(gap <= 0):
        return None, "degenerate_seed", 0
    movement = abs(kp - k0)
    if np.any(movement >= 0.38 * gap):
        return None, "neighbour_gap", 0
    if np.any(movement >= 0.10 * abs(k0)):
        return None, "large_prediction", 0
    two = np.any(movement >= 0.06 * abs(k0))
    stages = 0
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            origin = k0
            if two:
                mid_pred = (seeds + predicted) * 0.5
                if np.any(abs(np.sqrt(mid_pred) - k0) >= 0.06 * abs(k0)):
                    return None, "half_step_limit", 0
                stages = 1
                mid, R, L = _stage(0.5 * (Ae + A), 0.5 * (Be + B), mid_pred, R, L, equilibrate)
                origin = np.sqrt(mid)
                if (
                    np.any(origin.imag < 0)
                    or np.any(abs(origin - k0) >= np.minimum(0.06 * abs(k0), 0.4 * gap))
                    or np.any(
                        abs(origin - np.sqrt(mid_pred)) >= np.minimum(0.1 * gap, 0.005 * abs(k0))
                    )
                ):
                    return None, "midpoint_guard", stages
                predicted = 2 * mid - seeds
                kp = np.sqrt(predicted)
                if np.any(abs(kp - origin) >= 0.06 * abs(origin)) or np.any(
                    abs(kp - k0) >= 0.38 * gap
                ):
                    return None, "second_step_limit", stages
            stages += 1
            roots, right, left = _stage(A, B, predicted, R, L, equilibrate)
            k = np.sqrt(roots)
            if np.any(k.imag < 0):
                return None, "negative_attenuation", stages
            if np.any(abs(k - k0) >= 0.4 * gap):
                return None, "corrected_gap", stages
            if np.any(abs(k - origin) >= 0.06 * abs(origin)):
                return None, "corrected_step_limit", stages
            if np.any(abs(k - kp) >= np.minimum(0.1 * gap, 0.005 * abs(k0))):
                return None, "prediction_error", stages
    except _Fallback as exc:
        return None, str(exc), stages
    except FloatingPointError:
        return None, "nonfinite_iteration", stages
    return (roots, right, left), "", stages
