# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional LU reduction for the equilibrated generalized eigenproblem."""

import warnings

import numpy as np
import scipy.linalg as sla


class ReductionRejected(RuntimeError):
    """A numerical condition requires the original QZ solve."""


def _residual(A, B, X, values):
    # Normwise backward error in the equilibrated pencil. Scalar rescaling
    # of any eigenvector cancels. Check both right and adjoint equations.
    residual = A @ X - (B @ X) * values
    scale = (sla.norm(A, 1) + abs(values) * sla.norm(B, 1)) * np.sum(abs(X), axis=0)
    if np.any(scale <= 0):
        raise ReductionRejected("zero_vector")
    return np.max(np.sum(abs(residual), axis=0) / scale)


def reduced_eig(A, B):
    """Return the full finite spectrum with left and right eigenvectors.

    LAPACK xGETRF/xGETRS and xGECON. Factor B once and solve B X = A.
    If y^H X = lambda y^H, the original left vector solves B^H l = y.
    No inverse is formed. The original generalized QZ solver remains the
    reference because ill-conditioned B can amplify roundoff.
    """
    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        raise ReductionRejected("nonfinite_pencil")
    with warnings.catch_warnings():
        warnings.simplefilter("error", sla.LinAlgWarning)
        try:
            factors = sla.lu_factor(B, check_finite=False)
        except sla.LinAlgWarning as exc:
            raise ReductionRejected("singular_mass") from exc
    gecon = sla.get_lapack_funcs("gecon", (B,))
    rcond, info = gecon(factors[0], sla.norm(B, 1))
    if info or not np.isfinite(rcond) or rcond < 1.0e-9:
        raise ReductionRejected("ill_conditioned")
    X = sla.lu_solve(factors, A, check_finite=False)
    if not np.isfinite(X).all():
        raise ReductionRejected("nonfinite_reduction")
    lam, left, right = sla.eig(X, left=True, right=True, overwrite_a=True, check_finite=False)
    left = sla.lu_solve(factors, left, trans=2, check_finite=False)
    if not all(np.isfinite(x).all() for x in (lam, left, right)):
        raise ReductionRejected("nonfinite_modes")
    errors = [_residual(A, B, right, lam), _residual(A.conj().T, B.conj().T, left, lam.conj())]
    if not np.isfinite(errors).all() or max(errors) > 1.0e-10:
        raise ReductionRejected("backward_error")
    return lam, right, left


def check_projection(A, B, values, right, left, pick):
    """Verify selected reduced eigenvalues against the original pencil.

    For a simple eigenpair l^H A r = lambda l^H B r. A tiny global
    backward error can hide a large error in a long-wavelength eigenvalue
    when thin elements introduce much larger scales. Require agreement
    within sqrt(machine epsilon) relative to each projected mode. This
    numerical guard only chooses when to repeat the full QZ calculation.
    """
    r = right[:, pick]
    lh = left[:, pick].conj()
    lhs = np.sum(lh * (A @ r), axis=0)
    rhs = values[pick] * np.sum(lh * (B @ r), axis=0)
    scale = np.maximum(abs(lhs), abs(rhs))
    tolerance = np.sqrt(np.finfo(values.real.dtype).eps)
    if (
        np.any(~np.isfinite(scale))
        or np.any(scale == 0)
        or np.any(abs(lhs - rhs) > tolerance * scale)
    ):
        raise ReductionRejected("projected_eigenvalue")


def check_coupling(values, projection, normalization, diagnostics):
    """Screen the off-diagonal terms of the first-order modal perturbation.

    For F = B^-1 A, dF = B^-1 (dA - dB F). In the elastic basis,
    H_ij = l_i^H (dA - lambda_j dB) r_j / (l_i^H B r_i).
    The two-mode discriminant contains 4 H_ij H_ji. Compare its magnitude
    with the squared elastic gap, independent of eigenvector normalization.
    This is a local screening rule, not a bound on finite damping.
    """
    if len(values) < 2:
        diagnostics["coupling_ratio"] = 0.0
        return
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        h = projection / normalization[:, None]
        separation = abs(values[:, None] - values[None, :])
        np.fill_diagonal(separation, np.inf)
        # Only cross terms contribute. Keep the usual arithmetic at ordinary
        # scales, but avoid losing a resolvable ratio when the product alone
        # underflows or overflows. Invalid normalizations must still fail.
        np.fill_diagonal(h, 0.0)
        product = abs(h * h.T)
        mean = np.sqrt(product)
        tiny = np.finfo(product.dtype).tiny
        extreme = ~np.isfinite(product) | ((product < tiny) & (h != 0) & (h.T != 0))
        if extreme.any():
            mean[extreme] = np.sqrt(abs(h[extreme])) * np.sqrt(abs(h.T[extreme]))
        ratios = (mean / separation) * 2
    score = float(np.max(ratios))
    if np.isfinite(score):
        diagnostics["coupling_ratio"] = score
    if not np.isfinite(score) or score >= 1.0:
        raise ReductionRejected("modal_coupling")


def check_separation(A, B, values, right, left, pick, diagnostics):
    """Compare first-order eigenvalue sensitivity with local spectral gaps.

    For a simple root, delta lambda is l^H(delta A - lambda delta B)r
    divided by l^H B r. Estimate componentwise roundoff at n * eps.
    Absolute products preserve invariance to diagonal scaling of the pencil.
    Use all computed neighbours, even those outside the trapped set.
    """
    selected = values[pick]
    r, l = right[:, pick], left[:, pick]
    scale = abs(A) @ abs(r) + (abs(B) @ abs(r)) * abs(selected)
    numerator = np.sum(abs(l) * scale, axis=0)
    denominator = abs(np.sum(l.conj() * (B @ r), axis=0))
    distance = abs(selected[:, None] - values[None, :])
    distance[np.arange(len(pick)), pick] = np.inf
    gap = np.minimum(abs(selected), distance.min(axis=1))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        budget = len(A) * np.finfo(values.real.dtype).eps * numerator / denominator
        score = float(np.max(budget / gap))
    if np.isfinite(score):
        diagnostics["roundoff_gap_ratio"] = score
    # Require four orders of separation from the estimated roundoff scale.
    if not np.isfinite(score) or score >= 1.0e-4:
        raise ReductionRejected("spectral_separation")
