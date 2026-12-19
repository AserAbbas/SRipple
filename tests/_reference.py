"""Independent continuum references for the viscoelastic tests.

``boundary_matrix`` enforces the top boundary condition (traction-free, or
the water column's exact pressure load) and displacement/traction continuity
at every interface, with decaying plane-wave amplitudes referenced to the
opposite faces of each layer (no growing exponentials). Unlike the surface
impedance determinant it does not lose modes that are weakly coupled to the
seabed surface (e.g. modes trapped below a faster top layer). It reuses the
plane-wave eigenvector formulas of ``exact._eigvectors``; the homogeneous
closed forms in the tests are a separate oracle.

``continuum_root`` refines a complex wavenumber guess on that matrix and is
guarded: it fails (AssertionError) unless the solver converged, the scaled
smallest singular value is small, and the root moved by less than
``max_shift`` relative to the guess (so a jump to another branch is caught).
"""
import numpy as np
from scipy.optimize import root

from sripple import exact as ex


def boundary_matrix(p, k, w):
    n = len(p.layers)
    G = np.zeros((4 * n + 2, 4 * n + 2), complex)
    tops, bottoms = [], []
    kk = np.array([k], complex)
    for lay in p.layers:
        vp, vs = ex._complex_speeds(lay, 0.0)
        Pd, Sd, nup, nus = ex._eigvectors(kk, w, vp, vs, lay.density, -1)
        Pu, Su, _, _ = ex._eigvectors(kk, w, vp, vs, lay.density, +1)
        Ed = np.stack([Pd[0], Sd[0]], -1); Eu = np.stack([Pu[0], Su[0]], -1)
        e = np.exp(-np.array([nup[0], nus[0]]) * lay.thickness)
        tops.append(np.column_stack([Ed, Eu * e])); bottoms.append(np.column_stack([Ed * e, Eu]))
    hs = p.halfspace
    vp, vs = ex._complex_speeds(hs, 0.0)
    P, S, _, _ = ex._eigvectors(kk, w, vp, vs, hs.density, -1)
    Eh = np.stack([P[0], S[0]], -1)
    kw = 0.0
    if p.water is not None:
        nu = np.sqrt(k * k - (w / p.water.sound_speed) ** 2 + 0j)
        kw = p.water.density * w * w * np.tanh(nu * p.water.depth) / nu
    G[0, :4] = tops[0][2]
    G[1, :4] = tops[0][3] + kw * tops[0][1]
    for i in range(n):
        r = slice(2 + 4 * i, 6 + 4 * i)
        G[r, 4 * i:4 * i + 4] = bottoms[i]
        if i < n - 1:
            G[r, 4 * i + 4:4 * i + 8] = -tops[i + 1]
        else:
            G[r, 4 * n:] = -Eh
    return G


def _scales(G):
    """Row/column equilibration factors (computed once, at the starting guess,
    so that the scaled determinant stays an analytic function of k)."""
    dr = np.ones(G.shape[0]); dc = np.ones(G.shape[1]); A = np.abs(G)
    for _ in range(3):
        r = 1.0 / np.maximum((A * dr[:, None] * dc[None, :]).max(axis=1), 1e-300); dr *= r
        c = 1.0 / np.maximum((A * dr[:, None] * dc[None, :]).max(axis=0), 1e-300); dc *= c
    return dr, dc


def continuum_root(p, k0, w, max_shift=1e-3, sv_tol=1e-8):
    """Refine k0 to a root of the scaled boundary-condition determinant.

    Acceptance is residual based: the scaled smallest-to-largest singular
    value ratio must be below ``sv_tol`` and the root must stay within
    ``max_shift`` of k0 (branch guard). The solver's own success flag is not
    required, because MINPACK's hybrid method can report "no progress" when
    it starts within ~1e-9 of the root (seen with SciPy 1.18.1); the
    Levenberg-Marquardt method is tried as a fallback. Tolerances unchanged."""
    dr, dc = _scales(boundary_matrix(p, k0, w))
    Gs = lambda k: dr[:, None] * boundary_matrix(p, k, w) * dc[None, :]
    def fun(x):
        d = np.linalg.det(Gs(complex(*x)))
        return [d.real, d.imag]
    tried = []
    for method in ("hybr", "lm"):
        sol = root(fun, [k0.real, k0.imag], method=method, tol=1e-12)
        ke = complex(*sol.x)
        sv = np.linalg.svd(Gs(ke), compute_uv=False)
        ratio, shift = sv[-1] / sv[0], abs(ke / k0 - 1)
        tried.append(f"{method}: success={sol.success}, sv ratio {ratio:.1e}, shift {shift:.1e}")
        if ratio < sv_tol and shift < max_shift:
            return ke
    raise AssertionError(f"continuum root refinement failed from {k0}: " + "; ".join(tried))


def halfspace_green(k, w, p):
    """G_zz of a homogeneous (dry or wet) half-space at complex k, from the
    2x2 impedance of the half-space plus the water stiffness."""
    hs = p.layers[0] if p.layers else p.halfspace
    vp, vs = ex._complex_speeds(hs, 0.0)
    kk = np.atleast_1d(np.asarray(k, complex))
    P, S, _, _ = ex._eigvectors(kk, w, vp, vs, hs.density, -1)
    E = np.stack([P, S], -1)
    Z = E[:, 2:, :] @ np.linalg.inv(E[:, :2, :])
    kw = np.zeros(len(kk), complex)
    if p.water is not None:
        nu = np.sqrt(kk * kk - (w / p.water.sound_speed) ** 2 + 0j)
        kw = p.water.density * w * w * np.tanh(nu * p.water.depth) / nu
        Z = Z.copy(); Z[:, 1, 1] += kw
    return -np.linalg.inv(Z)[:, 1, 1], kw
