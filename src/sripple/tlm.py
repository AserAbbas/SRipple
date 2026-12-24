# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin-layer (TLM) modal solver for Scholte and Rayleigh waves.

Method
------
The sediment is discretized with Lagrange finite elements of order ``order``
in depth (Kausel's thin-layer method, higher-order variant following the
numerical approach in Mrinal Bhaumik's PM_Inv, see METHODS.md), the half-space with a perfectly
matched discrete layer (PMDL; linear elements, midpoint integration,
lengths growing geometrically, by a factor of 1.5 on the default fixed mesh), and the water column with pressure elements
(p = 0 at the sea surface). Fluid and solid are coupled at the seabed through
normal-stress continuity and the fluid momentum equation dp/dz = rho_w w^2 u_z.

Scaling the vertical solid unknowns and the fluid pressures by the wavenumber
makes the problem a linear generalized eigenproblem in k^2 at each frequency::

    (K0 - w^2 M + C(w)) phi = -k^2 K2 phi .

Modal amplitudes
----------------
For a unit vertical or inline point force at the solid surface, the response near the pole of
mode j has residue proportional to  phi_R[j] (phi_L[j]^H f) / (2 b_j),
b_j = phi_L^H (-K2) phi_R. The scaled inline load has magnitude 1/|k_j|. The returned amplitude for each sensor is the
coefficient of the mode's Hankel-function term (k_j times the residue of the
Green's function in k). This equals |phi_z(0)|^2 under Kausel normalization in
the dry vertical-force, vertical-receiver case, i.e. the vertical-component predominant-mode (VCPM) criterion of
Bhaumik and Cox (2026), Eqs. 7-8. Cite Abbas (2026), SRipple, for the
Scholte-wave and sensor-specific implementation.
Far-field geometric spreading, 1/sqrt(k r), is deliberately not included.

Viscoelastic modes
------------------
If any layer or the half-space carries its own damping ratios (``dp``, ``ds``;
see ``profile.Layer``) or a scalar ``damping`` > 0 is passed, the moduli are
complex (correspondence principle): M* = M (1 - 2 i dp), mu* = mu (1 - 2 i ds)
at the frequency being solved. Scalar damping supplies missing ratios
using the same law. The eigenvalues are then complex,
k = k_r + i alpha, with alpha > 0 the modal attenuation (Np/m) of the
outgoing wave exp(i k x - i w t). ``velocity`` is the phase velocity
w / k_r and ``attenuation`` is alpha; ``modal_damping`` = alpha / k_r is the
Rayleigh/Scholte-wave damping ratio D_R (Lai and Rix 1998). This is the exact
eigen-solution of the damped thin-layer system, not a first-order
perturbation; the reported modes are the viscoelastic continuations of the
trapped elastic modes (identified by perturbation-guided matching). D_R is not
bounded by the material damping ratios: for dispersive modes it scales roughly
with c / U (phase over group velocity). The default loss law has no intrinsic dispersion.
With Kjartansson or Kelvin-Voigt damping the solver resolves the moduli at each frequency.
The water is lossless.

Scope
-----
The automatic search selects trapped elastic seeds below the resolved
half-space shear speed. Their damped continuations can cross this speed.
The solver does not search independently for leaky modes.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from math import ulp
from typing import Iterable, Optional

import numpy as np
import scipy.linalg as sla
from numpy.polynomial.legendre import leggauss

from . import modal_result as _modal_result
from .control import checkpoint, contextual_task, controlled
from .profile import (
    SeabedProfile,
    _boolean,
    _damping_ratio,
    _integer_count,
    _positive_scalar,
    complex_moduli,
)
from .provenance import run_metadata as build_run_metadata

# Keep existing imports from tlm working for callers and notebook helpers.
ModalResult = _modal_result.ModalResult
_positive_gauge_length = _modal_result._positive_gauge_length

__all__ = [
    "MeshOptions",
    "ModalResult",
    "compute_modes",
    "SENSORS",
    "ElasticReference",
    "elastic_reference",
    "convergence_check",
    "MeshLimitError",
    "legacy_search_band",
]

#: Sensor keys returned in ``ModalResult.amplitude``.
SENSORS = ("uz", "ux", "p", "exx")


def _check_psv_source(direction):
    if not isinstance(direction, str) or direction not in ("vertical", "radial"):
        raise ValueError(
            "For Rayleigh or Scholte modes choose source_direction='vertical' or 'radial' (+x). For a transverse force use compute_love_modes."
        )


class MeshLimitError(MemoryError):
    """The requested mesh exceeds its configured unknown-count limit."""


@dataclass(frozen=True)
class MeshOptions:
    """Depth discretization and half-space truncation controls for P-SV modes.
    
    Parameters
    ----------
    order : int, default 5
        Positive polynomial order of finite-layer depth elements.
    elements_per_wavelength : float, default 3
        Positive resolution factor: layer element length is capped at
        layer_vs/(maximum_frequency*elements_per_wavelength). Buried low-speed
        layers receive their own wavelength-based cap.
    n_pml : int, default 35
        Positive number of perfectly matched discrete half-space elements.
    pml_first_length : float, default .5
        First half-space element length in metres. MeshOptions.for_profile
        sizes this from wavelength when extra controls are needed.
    pml_growth : float, default 1.5
        Successive half-space length ratio, greater than one. Smaller ratios
        resolve the half-space more finely; increase n_pml to retain its depth.
    water_mesh : {'graded', 'conservative'}, default 'graded'
        graded resolves the interface and caps sizes by acoustic wavelength.
        conservative caps the entire water column by min(Vs_min,c_water) and
        can be much more expensive for soft seabeds under deep water.
    water_elements_per_wavelength : float or None, default None
        Positive independent water resolution factor; None uses the solid factor.
    design_frequency_hz : float or None, default None
        Set a common upper frequency for fixed-grid comparisons. The design
        profile uses storage speeds at that frequency. Physical properties
        are still evaluated at each requested frequency. Automatic accuracy
        checks may refine the grid independently for each band.
    max_dof : int or None, default None
        Positive maximum dense matrix dimension, checked before allocation.
        None supplies no matrix-size cap at this level.
    min_elements_per_layer, min_water_elements : int, default 1
        Minimum elements per finite solid layer and across the water column.
        The accuracy controller raises these floors to test thin layers even
        when changing the wavelength criterion leaves one element in place.
    
    Notes
    -----
    Total half-space depth is pml_first_length*(pml_growth**n_pml-1)/(pml_growth-1).
    Retain sufficient depth when changing element size/growth. Automatic checks
    refine solid, water and half-space independently and together. A fixed mesh
    is not itself a passed accuracy check.
    """

    order: int = 5
    elements_per_wavelength: float = 3.0
    n_pml: int = 35
    pml_first_length: float = 0.5
    water_mesh: str = "graded"
    water_elements_per_wavelength: Optional[float] = None
    max_dof: Optional[int] = None  # checked before allocating the dense system matrices
    pml_growth: float = 1.5
    design_frequency_hz: Optional[float] = None
    min_elements_per_layer: int = 1
    min_water_elements: int = 1

    @classmethod
    def for_profile(cls, profile, frequencies, **options):
        """Use wavelength-based half-space sizing with optional mesh controls.

        The design frequency, if specified, must cover the entire frequency
        grid. Use MeshOptions directly to prescribe the first element in m.
        """
        f = _check_frequencies(frequencies)
        if "pml_first_length" in options:
            raise ValueError("For a fixed pml_first_length, use MeshOptions directly.")
        mesh = cls(**options)
        ceiling = mesh.design_frequency_hz or float(f.max())
        if ceiling < f.max():
            raise ValueError("design_frequency_hz must cover every requested frequency")
        return replace(mesh, pml_first_length=min(0.5, 0.05 * profile.vs_min / ceiling))

    def __post_init__(self) -> None:
        for name in ("design_frequency_hz", "water_elements_per_wavelength"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _positive_scalar(value, name))
        for name in ("elements_per_wavelength", "pml_first_length", "pml_growth"):
            object.__setattr__(self, name, _positive_scalar(getattr(self, name), name))
        if self.pml_growth <= 1:
            raise ValueError("pml_growth must be finite and greater than one")
        if self.max_dof is not None:
            object.__setattr__(self, "max_dof", _integer_count(self.max_dof, "max_dof"))
        for name in ("order", "n_pml", "min_elements_per_layer", "min_water_elements"):
            object.__setattr__(self, name, _integer_count(getattr(self, name), name))
        if self.water_mesh not in ("graded", "conservative"):
            raise ValueError("water_mesh must be 'graded' or 'conservative'")


# ----------------------------------------------------------------------------
# element integrals
# ----------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _reference_integrals(order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrals of N^T N, N^T dN and dN^T dN on [-1, 1] for equally spaced
    Lagrange nodes, by (order+1)-point Gauss-Legendre quadrature (exact)."""
    nodes = np.linspace(-1.0, 1.0, order + 1)
    gp, gw = leggauss(order + 1)
    n = order + 1
    NN = np.zeros((n, n))
    NB = np.zeros((n, n))
    BB = np.zeros((n, n))
    for x, w in zip(gp, gw):
        N = np.empty(n)
        B = np.empty(n)
        for i in range(n):
            o = np.delete(nodes, i)
            N[i] = np.prod((x - o) / (nodes[i] - o))
            B[i] = sum(
                np.prod((x - np.delete(o, m)) / (nodes[i] - np.delete(o, m))) / (nodes[i] - o[m])
                for m in range(order)
            )
        NN += w * np.outer(N, N)
        NB += w * np.outer(N, B)
        BB += w * np.outer(B, B)
    return NN, NB, BB


def _element_sizes(
    segments: list[tuple[float, float]],
    f_max: float,
    opts: MeshOptions,
    first: float,
    growth: float,
    *,
    water: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Element sizes for consecutive segments (thickness, local shear or sound
    speed), starting at the reference surface (the seabed) and growing
    geometrically, capped by the local wavelength criterion."""
    sizes, seg = [], []
    s = first
    minimum = opts.min_water_elements if water else opts.min_elements_per_layer
    for i, (h, c) in enumerate(segments):
        cap = c / (f_max * opts.elements_per_wavelength)
        # Local thickness cap keeps refinement of thin layers local. Preserve
        # the original grading for fixed meshes and for thick layers.
        if minimum > 1:
            cap = min(cap, h / minimum)
        z = 0.0
        while z < h:
            if len(sizes) % 64 == 0:
                checkpoint()
            remaining = h - z
            e = min(s, cap, remaining)
            if remaining - e < 0.3 * min(s, cap):  # avoid a sliver at the boundary
                e = remaining
            if e <= 0 or z + e <= z:
                raise ValueError("Element size cannot be represented at this model scale")
            # A one-ulp tail within a segment would amplify roundoff through
            # 1/J in assembly. A whole thin layer starts at z = 0 and is valid.
            if z > 0 and remaining <= ulp(h):
                raise ValueError(f"Roundoff-sized mesh remainder in segment {i} ({remaining:g} m)")
            sizes.append(e)
            seg.append(i)
            # z + (h - z) can round below h even when the segment is complete.
            z = h if e == remaining else z + e
            s *= growth
            if opts.max_dof is not None and len(sizes) * opts.order > opts.max_dof:
                raise MeshLimitError(f"Mesh needs more than {opts.max_dof} unknowns")
    return np.asarray(sizes), np.asarray(seg, dtype=int)


def _moduli(m, damping: float):
    """(lambda + 2 mu, mu) of a Layer or HalfSpace from the shared resolver
    ``profile.complex_moduli`` (complex when damped, real otherwise)."""
    return complex_moduli(m, damping)


def _elastic_D(M, mu):
    """Constitutive blocks from the P-wave modulus M = lambda + 2 mu and mu
    (real or complex)."""
    lam = M - 2 * mu
    dt = complex if np.iscomplexobj(M) or np.iscomplexobj(mu) else float
    Dzz = np.array([[M, 0.0], [0.0, mu]], dtype=dt)
    Dzy = np.array([[0.0, lam], [mu, 0.0]], dtype=dt)
    Dyy = np.array([[mu, 0.0], [0.0, M]], dtype=dt)
    return Dzz, Dzy, Dyy


# ----------------------------------------------------------------------------
# assembly
# ----------------------------------------------------------------------------
@dataclass
class _System:
    K2: np.ndarray
    K0: np.ndarray
    M: np.ndarray
    n_solid: int  # number of solid nodes (each has x and scaled-z unknowns)
    i_x0: int  # seabed horizontal unknown
    i_z0: int  # seabed vertical (scaled) unknown
    i_p0: Optional[int]  # seabed pressure (scaled) unknown
    rho_w: float = 0.0

    def operator(self, omega: float) -> np.ndarray:
        A = self.K0 - omega * omega * self.M
        if self.i_p0 is not None:
            # Carcione et al. (2018), Eq. 6 and Sec. 3, DOI 10.1093/gji/ggy262.
            # Normal traction and water momentum. See Voss and Stammberger, Eq. 1 for the
            # displacement-pressure blocks. SRipple solves for k^2 at fixed w.
            # The scaled fluid unknown has the sign of normal tensile stress
            # (minus compression-positive pressure). Both couplings change
            # sign together. The public p coefficient is a magnitude.
            A[self.i_z0, self.i_p0] += 1.0
            A[self.i_p0, self.i_z0] += self.rho_w * omega * omega
        return A


def _resolve_mesh(profile, f, mesh):
    """Bound the first absorbing element by 1/20 of the shortest input S wavelength."""
    ceiling = float(f.max()) if mesh is None else (mesh.design_frequency_hz or float(f.max()))
    wavelength = profile.vs_min / ceiling
    if mesh is None:
        # Same starting ratio as the adaptive solver. Keep the historical cap.
        return MeshOptions.for_profile(profile, f)
    if mesh.pml_first_length > 0.25 * wavelength:
        warnings.warn(
            f"pml_first_length={mesh.pml_first_length:g} m exceeds 1/4 of the shortest "
            f"input S wavelength ({wavelength:g} m). This explicit mesh may lose modes. "
            "Omit mesh for automatic sizing or check with compute_modes_auto.",
            UserWarning,
            stacklevel=3,
        )
    return mesh


def _mesh_design(profile, f, mesh, damping):
    upper = float(f.max())
    design = mesh.design_frequency_hz
    if design is None:
        return upper, None
    if design < upper:
        raise ValueError("design_frequency_hz must cover every requested frequency")
    # Only geometry uses this profile. No eigenproblem is solved at the ceiling.
    return design, profile.at_frequency(design, damping)


def _assemble(
    profile: SeabedProfile, f_max: float, opts: MeshOptions, damping: float = 0.0, *, geometry=None
) -> _System:
    checkpoint("assembly_started", frequency_max=float(f_max))
    d = opts.order
    if opts.max_dof is not None and d > opts.max_dof:
        raise MeshLimitError("Element order exceeds the configured unknown-count limit")
    NN, NB, BB = _reference_integrals(d)
    fk = 1.0 / (opts.elements_per_wavelength * 1.5)
    sizing = profile if geometry is None else geometry
    lam_min = sizing.vs_min / f_max
    first, growth = lam_min * fk * np.exp(fk), np.exp(fk)

    # ---- solid layers (seabed downward)
    segs = [(l.thickness, l.vs) for l in sizing.layers]
    sizes, seg = _element_sizes(segs, f_max, opts, first, growth)
    n_el = len(sizes)
    n_nodes = n_el * d + 1 + opts.n_pml  # + PMDL nodes (last one clamped)
    nd = 2 * n_nodes
    # Plan both media before allocating any dense system matrices.
    fsizes = None
    wat = profile.water
    if wat is not None:
        cap_speed = (
            wat.sound_speed if opts.water_mesh == "graded" else min(sizing.vs_min, wat.sound_speed)
        )
        if opts.water_elements_per_wavelength is None:
            wopts, wfirst, wgrowth = opts, first, growth
        else:
            wopts = replace(opts, elements_per_wavelength=opts.water_elements_per_wavelength)
            fkw = 1.0 / (wopts.elements_per_wavelength * 1.5)
            wfirst, wgrowth = lam_min * fkw * np.exp(fkw), np.exp(fkw)
        fsizes, _ = _element_sizes(
            [(wat.depth, cap_speed)], f_max, wopts, wfirst, wgrowth, water=True
        )
    total_dof = nd - 2 + (0 if fsizes is None else len(fsizes) * d)
    if opts.max_dof is not None and total_dof > opts.max_dof:
        raise MeshLimitError(f"Mesh needs {total_dof} unknowns; configured limit is {opts.max_dof}")
    damped = profile.max_damping(damping) > 0
    dt = complex if damped else float
    Kzz = np.zeros((nd, nd), dt)
    Kzy = np.zeros((nd, nd), dt)
    Kyy = np.zeros((nd, nd), dt)
    Ms = np.zeros((nd, nd))
    I2 = np.eye(2)
    for e, (L, i) in enumerate(zip(sizes, seg)):
        if e % 32 == 0:
            checkpoint()
        lay = profile.layers[i]
        Dzz, Dzy, Dyy = _elastic_D(*_moduli(lay, damping))
        J = 0.5 * L
        sl = slice(2 * e * d, 2 * e * d + 2 * (d + 1))
        # Bhaumik & Cox (2026), Eqs. 1-3 (METHODS.md). NN, NB, BB integrate
        # shape products with zero, one and two derivatives on [-1, 1].
        # Changing to depth in m gives the factors J, 1 and 1/J.
        Kzz[sl, sl] += np.kron(NN, Dzz) * J
        Kzy[sl, sl] += -np.kron(NB, Dzy) + np.kron(NB.T, Dzy.T)
        Kyy[sl, sl] += np.kron(BB, Dyy) / J
        Ms[sl, sl] += np.kron(NN, I2) * (J * lay.density)

    # ---- PMDL half-space: linear elements, one-point (midpoint) integration
    hs = profile.halfspace
    Dzz, Dzy, Dyy = _elastic_D(*_moduli(hs, damping))
    N1 = np.kron(np.array([[0.5, 0.5]]), I2)
    B1 = np.kron(np.array([[-0.5, 0.5]]), I2)
    base = 2 * n_el * d
    for m in range(opts.n_pml):
        L = opts.pml_first_length * opts.pml_growth**m
        J = 0.5 * L
        B = B1 / J
        sl = slice(base + 2 * m, base + 2 * m + 4)
        Kzz[sl, sl] += N1.T @ Dzz @ N1 * (2 * J)
        Kzy[sl, sl] += (-N1.T @ Dzy @ B + B.T @ Dzy.T @ N1) * (2 * J)
        Kyy[sl, sl] += B.T @ Dyy @ B * (2 * J)
        Ms[sl, sl] += N1.T @ N1 * (2 * J * hs.density)
    keep = slice(0, nd - 2)  # clamp the deepest PMDL node
    Kzz, Kzy, Kyy, Ms = (A[keep, keep] for A in (Kzz, Kzy, Kyy, Ms))

    x = np.arange(0, Kzz.shape[0], 2)
    y = x + 1
    ns = len(x)
    Z = np.zeros((ns, ns), dt)
    # Bhaumik & Cox (2026), Eq. 5. The scaled solid problem is linear in k^2.
    # SRipple adds the pressure unknowns and coupling in _System.operator.
    K2 = np.block([[Kzz[np.ix_(x, x)], Z], [-Kzy[np.ix_(y, x)], Kzz[np.ix_(y, y)]]])
    K0 = np.block([[Kyy[np.ix_(x, x)], Kzy[np.ix_(x, y)]], [Z, Kyy[np.ix_(y, y)]]])
    Zr = np.zeros((ns, ns))
    M = np.block([[Ms[np.ix_(x, x)], Zr], [Zr, Ms[np.ix_(y, y)]]])

    if profile.water is None:
        return _System(K2, K0, M, ns, 0, ns, None)

    # Dong et al. (2021), Eq. 13, DOI 10.3390/jmse9080840.
    # ---- water column (seabed upward), pressure unknowns, p = 0 at the surface
    wat = profile.water  # fluid geometry was planned before dense allocation
    nf = len(fsizes) * d + 1
    Af = np.zeros((nf, nf))
    Gf = np.zeros((nf, nf))
    for e, L in enumerate(fsizes):
        J = 0.5 * L
        sl = slice(e * d, e * d + d + 1)
        Af[sl, sl] += NN * J
        Gf[sl, sl] += BB / J
    Af, Gf = Af[:-1, :-1], Gf[:-1, :-1]  # drop the sea-surface node (p = 0)
    n_s, n_f = 2 * ns, nf - 1
    K2t = np.zeros((n_s + n_f, n_s + n_f), dt)
    K0t = np.zeros_like(K2t)
    Mt = np.zeros((n_s + n_f, n_s + n_f))
    K2t[:n_s, :n_s] = K2
    K0t[:n_s, :n_s] = K0
    Mt[:n_s, :n_s] = M
    K2t[n_s:, n_s:] = Af
    K0t[n_s:, n_s:] = Gf
    Mt[n_s:, n_s:] = Af / wat.sound_speed**2
    return _System(K2t, K0t, Mt, ns, 0, ns, n_s, wat.density)


# ----------------------------------------------------------------------------
# per-frequency solve
# ----------------------------------------------------------------------------
def _equilibrate(A: np.ndarray, B: np.ndarray, n_iter: int = 8):
    """Diagonal row/column scaling (Ruiz) of the pencil (A, B). Solid
    displacement and fluid pressure unknowns differ by many orders of
    magnitude; scaling leaves the eigenvalues unchanged mathematically but
    removes their sensitivity to rounding (physics review, finding F2)."""
    n = A.shape[0]
    dr = np.ones(n)
    dc = np.ones(n)
    # Private Fortran buffers can be scaled and consumed by LAPACK in place.
    # The caller matrices (including cached references) stay untouched.
    As, Bs = np.array(A, copy=True, order="F"), np.array(B, copy=True, order="F")
    for _ in range(n_iter):
        checkpoint()
        # Each magnitude buffer serves both reductions, then is released.
        # This halves full-matrix absolute-value passes without retaining two.
        magnitude = np.abs(As)
        rows, columns = magnitude.max(axis=1), magnitude.max(axis=0)
        del magnitude
        magnitude = np.abs(Bs)
        np.maximum(rows, magnitude.max(axis=1), out=rows)
        np.maximum(columns, magnitude.max(axis=0), out=columns)
        del magnitude
        rr = 1.0 / np.sqrt(np.where(rows > 0, rows, 1.0))
        cc = 1.0 / np.sqrt(np.where(columns > 0, columns, 1.0))
        As *= rr[:, None]
        As *= cc[None, :]
        Bs *= rr[:, None]
        Bs *= cc[None, :]
        dr *= rr
        dc *= cc
    return As, Bs, dr, dc


def _elastic_mask(k, w, vmin, vmax):
    """Apply the existing real-root criterion and count borderline rejections."""
    in_band = np.isfinite(k) & (k.real > 0) & (k.real >= w / vmax) & (k.real <= w / vmin)
    scale = np.abs(k)
    imag = np.abs(k.imag)
    real = imag <= 1e-6 * scale
    nearby = in_band & ~real & (imag <= 1e-4 * scale)
    return in_band & real, int(np.count_nonzero(nearby))


def _solve_one(
    sys_: _System, f: float, vmin: float, vmax: float, amplitudes: bool, source_direction="vertical"
):
    w = 2 * np.pi * f
    A = sys_.operator(w)
    B = -sys_.K2
    lam, VR, VL = _eig(A, B, amplitudes)
    k = np.sqrt(lam.astype(complex))
    ok, discarded = _elastic_mask(k, w, vmin, vmax)
    idx = np.where(ok)[0]
    kr = k.real[idx]
    order = np.argsort(-kr)  # slowest mode first
    idx, kr = idx[order], kr[order]
    v = w / kr
    att = np.zeros(len(idx))
    st = np.ones(len(idx), bool)
    diag = {
        "eig_solves": 1,
        "rejected_steps": 0,
        "max_ratio": 0.0,
        "n_elastic": len(idx),
        "near_real_discarded": discarded,
    }
    if not amplitudes:
        return v, None, att, st, diag
    return v, _amplitudes(sys_, VR[:, idx], VL[:, idx], B, kr, source_direction), att, st, diag


def _amplitudes(sys_: _System, VR, VL, B, kr, source_direction="vertical") -> dict:
    """Hankel-coefficient amplitudes of the modes in the columns of VR/VL.
    ``kr`` is the (possibly complex) modal wavenumber; the radial and strain
    factors use |k| and |k|^2 because the scaled formulation carries k, not
    its real part."""
    kr = np.abs(np.asarray(kr))
    out = {s: np.full(len(kr), np.nan) for s in SENSORS}
    for j in range(len(kr)):
        r, l = VR[:, j], VL[:, j]
        # Beyn (2012), Theorem 2.4, Eqs. 5-6 (10.1016/j.laa.2011.03.030).
        # Cylindrical transform and source/receiver factors: B. Wu et al.
        # (2025), Eqs. 1-2 (10.1093/gji/ggae367). See METHODS.md for scaling.
        # SRipple's simple-pole residue for A - k^2 B. The Hankel integral's
        # k cancels the k from d(k^2)/dk. Left and right vectors may differ.
        b = np.conj(l) @ (B @ r)
        # Lellouch et al. (2024), Eq. 1, doi:10.1029/2023GL105885, separates
        # source and receiver factors for dry Rayleigh modes. In this scaled
        # pencil the x equation was divided by k: the load has magnitude 1/|k|.
        # The left vector projects that load even with water and material loss.
        lf = (
            np.conj(l[sys_.i_z0])
            if source_direction == "vertical"
            else np.conj(l[sys_.i_x0]) / kr[j]
        )
        scale = abs(lf) / (2 * abs(b))
        out["uz"][j] = abs(r[sys_.i_z0]) * scale
        out["ux"][j] = kr[j] * abs(r[sys_.i_x0]) * scale
        # Local inline plane-wave derivative for ranking, not a finite-offset trace.
        # Hubbard et al. (2022), Eqs. 24-29, DOI 10.3390/s22124589.
        out["exx"][j] = kr[j] * out["ux"][j]
        if sys_.i_p0 is not None:
            # Receiver samples pressure on the water side at the seabed.
            # Liang et al. (2022), Eq. 19, DOI 10.3390/s22145344.
            out["p"][j] = abs(r[sys_.i_p0]) * scale
    return out


def _reduced_eig(A, B, vectors):
    from ._reduced import reduced_eig

    checkpoint("eigenproblem_started", matrix_size=int(A.shape[0]))
    As, Bs, dr, dc = _equilibrate(A, B)
    lam, vr, vl = reduced_eig(As, Bs)
    checkpoint("eigenproblem_finished", matrix_size=int(A.shape[0]))
    if vectors:
        return lam, dc[:, None] * vr, dr[:, None] * vl
    return lam, None, None


def _eig(A, B, vectors: bool):
    checkpoint("eigenproblem_started", matrix_size=int(A.shape[0]))
    As, Bs, dr, dc = _equilibrate(A, B)
    if vectors:
        lam, VL, VR = sla.eig(
            As, Bs, left=True, right=True, check_finite=False, overwrite_a=True, overwrite_b=True
        )
        result = lam, dc[:, None] * VR, dr[:, None] * VL
    else:
        result = sla.eigvals(As, Bs, check_finite=False, overwrite_a=True), None, None
    checkpoint("eigenproblem_finished", matrix_size=int(A.shape[0]))
    return result


def _assign(lam_c, lam_pred):
    """See below; returns (pick, confident, d1/d2 ratio)."""
    return _assign_impl(lam_c, lam_pred)


def _assign_impl(lam_c, lam_pred):
    """One-to-one assignment of predicted k^2 values to candidate eigenvalues
    (distances in k), and a per-prediction confidence flag: the assigned
    candidate must be closer than 0.5 times the nearest other candidate.
    The 0.5 gate was calibrated against a 16-step continuation (1190 modes,
    three profiles, 2-100 Hz): every wrong direct assignment had d1/d2 >= 0.66."""
    from scipy.optimize import linear_sum_assignment

    kc = np.sqrt(np.asarray(lam_c, complex))
    kp = np.sqrt(np.asarray(lam_pred, complex))
    d = np.abs(kc[None, :] - kp[:, None])
    d[:, ~np.isfinite(kc)] = np.inf
    big = 1e300
    rows, cols = linear_sum_assignment(np.where(np.isfinite(d), d, big))
    pick = np.empty(len(kp), int)
    pick[rows] = cols
    d1 = d[np.arange(len(kp)), pick]
    d_other = d.copy()
    d_other[np.arange(len(kp)), pick] = np.inf
    d2 = d_other.min(axis=1) if d.shape[1] > 1 else np.full(len(kp), np.inf)
    ratio = np.where(np.isfinite(d2), d1 / np.where(d2 > 0, d2, np.inf), 0.0)
    ok = np.isfinite(d1) & (d1 < 0.5 * d2)
    return pick, ok, ratio


def _elastic_selection(sys_e: _System, f: float, vmin: float, vmax: float, *, reduced=False):
    """Selected trapped elastic eigenpairs at one frequency (slowest first):
    (k^2 values, right vectors, left vectors, count of borderline rejections, nearest elastic gaps)."""
    w = 2 * np.pi * f
    solver = _reduced_eig if reduced else _eig
    Ae, Be = sys_e.operator(w), -sys_e.K2
    lam_e, VRe, VLe = solver(Ae, Be, True)
    k = np.sqrt(lam_e.astype(complex))
    ok, discarded = _elastic_mask(k, w, vmin, vmax)
    idx = np.where(ok)[0]
    idx = idx[np.argsort(-k.real[idx])]
    # Include excluded roots when bounding a local sparse correction.
    gap = np.empty(len(idx))
    for j, i in enumerate(idx):
        distance = np.abs(k - k[i])
        distance[i] = np.inf
        gap[j] = np.min(np.where(np.isfinite(distance), distance, np.inf))
    if reduced:
        from ._reduced import ReductionRejected, check_projection

        check_projection(Ae, Be, lam_e, VRe, VLe, idx)
        # A nearly coincident pair or a root on a search boundary may
        # change the elastic mode count or rank under small perturbations.
        if discarded or np.any(gap < 1.0e-4 * abs(k[idx])):
            raise ReductionRejected("elastic_gap")
        for bound in (w / vmin, w / vmax):
            if np.any(abs(k - bound) < 2.0e-9 * bound) or np.any(
                abs(k[idx] - bound) < 1.0e-5 * bound
            ):
                raise ReductionRejected("band_edge")
    return lam_e[idx].real.astype(complex), VRe[:, idx], VLe[:, idx], discarded, gap


def _solve_with_fallback(*args, damped_solver, **kwargs):
    """Reject the entire trial frequency before returning any partial modes."""
    if damped_solver not in ("reduced", "auto"):
        return _solve_damped(*args, damped_solver=damped_solver, **kwargs)
    from ._reduced import ReductionRejected

    scores = {}
    try:
        trial = _solve_damped(*args, damped_solver=damped_solver, scores=scores, **kwargs)
        if not trial[3].all() or not len(trial[3]):
            raise ReductionRejected("unresolved")
        trial[-1].update(scores)
        trial[-1]["reduced_used"] = 1
        return trial
    except (ReductionRejected, np.linalg.LinAlgError, FloatingPointError) as exc:
        reason = str(exc) if isinstance(exc, ReductionRejected) else "factorization"
    result = _solve_damped(*args, damped_solver="dense", **kwargs)
    result[-1].update(scores)
    result[-1]["reduced_fallback_reason"] = reason
    return result


def _predict_damped(lam0, R, L, discarded, gap, dA, dB, Be, damped_solver, scores):
    """Compute the first variation and screen coupled modes in automatic trials."""
    Lc = np.conj(L)
    change_a, change_b = dA @ R, dB @ R
    normalization = np.sum(Lc * (Be @ R), 0)
    if damped_solver == "auto":
        from ._reduced import check_coupling

        # Also guard elastic selections supplied by the reference cache.
        if discarded or np.any(gap < 1.0e-4 * abs(np.sqrt(lam0))):
            from ._reduced import ReductionRejected

            raise ReductionRejected("elastic_gap")
        check_coupling(lam0, Lc.T @ (change_a - lam0 * change_b), normalization, scores)
    return (np.sum(Lc * change_a, 0) - lam0 * np.sum(Lc * change_b, 0)) / normalization


def _solve_damped(
    sys_e: _System,
    sys_d: _System,
    f: float,
    vmin: float,
    vmax: float,
    amplitudes: bool,
    h_min: float = 1.0 / 8192,
    max_solves: int = 160,
    selection=None,
    source_direction="vertical",
    damped_solver="dense",
    scores=None,
):
    """Viscoelastic continuation of the trapped elastic modes along the pencil
    path A(s) = Ae + s (Ad - Ae), B(s) = Be + s (Bd - Be), s in [0, 1] (a linear
    interpolation of the matrices, not necessarily of every damping
    parameter). The first prediction uses the elastic eigenpair sensitivity
    l^H (dA - k^2 dB) r / (l^H Be r); later steps use a secant slope. Each step
    is accepted when the one-to-one assignment is confident for every
    still-resolved mode, otherwise the step is halved. At the minimum step (or
    the solve budget) modes that are still ambiguous are marked unresolved:
    their slots are returned as NaN with status False, never removed.
    ``max_solves`` bounds the intermediate (ramp) eigenproblems; the elastic
    and target solves are counted separately in the diagnostics, so the total
    is at most max_solves + 2. Near
    an exceptional point two damped branches can approach within ~1% in k
    (seen at 30% shear damping); the small minimum step lets the secant path
    pass such points, and growth after each accepted step keeps the count of
    eigenproblems low (37 in that case). ``selection`` may supply cached
    elastic eigenpairs (``_elastic_selection``).
    Returns (velocity, amplitudes or None, alpha, status, diagnostics), one
    entry per elastic mode, in elastic order."""
    w = 2 * np.pi * f
    Ae, Be = sys_e.operator(w), -sys_e.K2
    Ad, Bd = sys_d.operator(w), -sys_d.K2
    reduced = damped_solver in ("auto", "reduced")
    lam0, R, L, discarded, gap = (
        selection
        if selection is not None
        else _elastic_selection(sys_e, f, vmin, vmax, reduced=reduced)
    )
    n = len(lam0)
    diag = {
        "ramp_reuses": 0,
        "eig_solves": 0 if selection is not None else 1,
        "rejected_steps": 0,
        "max_ratio": 0.0,
        "n_elastic": n,
        "near_real_discarded": discarded,
    }
    if n == 0:
        return (
            np.zeros(0),
            ({s: np.zeros(0) for s in SENSORS} if amplitudes else None),
            np.zeros(0),
            np.zeros(0, bool),
            diag,
        )
    dA, dB = Ad - Ae, Bd - Be
    slope = _predict_damped(lam0, R, L, discarded, gap, dA, dB, Be, damped_solver, scores)
    candidate = None
    reason = "near_real_discarded" if damped_solver == "sparse" and discarded else ""
    stages = 0
    if damped_solver == "sparse" and discarded == 0:
        from ._sparse_target import correct_target

        checkpoint("sparse_correction", frequency=float(f))
        candidate, reason, stages = correct_target(
            Ad, Bd, lam0, lam0 + slope, R, L, gap, _equilibrate, Ae, Be
        )
        if candidate is not None:
            pick, conf, ratio = _assign(candidate[0], lam0 + slope)
            if not conf.all() or not np.array_equal(pick, np.arange(n)):
                reason = "assignment"
                candidate = None
    diag["sparse_fallback_reason"] = reason
    diag["sparse_stages"] = stages
    diag["sparse_used"] = int(candidate is not None)
    diag["sparse_fallback"] = int(damped_solver == "sparse" and candidate is None)
    if candidate is None:
        solver = _reduced_eig if reduced else _eig
        lam_T, VRT, VLT = solver(Ad, Bd, amplitudes or reduced)
        diag["eig_solves"] += 1
        pick, conf, ratio = _assign(lam_T, lam0 + slope)
    else:
        lam_T, VRT, VLT = candidate
    if reduced and (discarded or not conf.all() or np.any(ratio > 0.25)):
        from ._reduced import ReductionRejected

        raise ReductionRejected("assignment")
    if reduced:
        from ._reduced import check_projection

        check_projection(Ad, Bd, lam_T, VRT, VLT, pick)
    if damped_solver == "auto":
        from ._reduced import check_separation

        check_separation(Ad, Bd, lam_T, VRT, VLT, pick, scores)
    resolved = np.ones(n, bool)
    if conf.all():
        diag["max_ratio"] = float(np.max(ratio))
    else:  # adaptive continuation
        # A rejected trial can be revisited from a closer accepted point.
        # Its full eigenvalue spectrum depends only on the exact ramp fraction
        # for this one pencil. Assignment still uses the updated predictor.
        pending = {}
        s, cur, h, n_trials = 0.0, lam0.copy(), 0.25, 0
        while s < 1.0 - 1e-12:
            checkpoint("continuation_step", frequency=float(f), fraction=float(s))
            h = min(h, 1.0 - s)
            s_new = s + h
            exhausted = n_trials >= max_solves  # preserve the original trial budget
            if exhausted:
                h, s_new = 1.0 - s, 1.0  # no more intermediate solves: finish on the target
            if s_new >= 1.0 - 1e-12:
                s_new, lam_s = 1.0, lam_T
            else:
                n_trials += 1
                if s_new in pending:
                    lam_s = pending[s_new]
                    diag["ramp_reuses"] += 1
                else:
                    lam_s = _eig(Ae + s_new * dA, Be + s_new * dB, False)[0]
                    diag["eig_solves"] += 1
            p_s, c_s, r_s = _assign(lam_s, cur + slope * h)
            if c_s[resolved].all() or h <= h_min or exhausted:
                resolved &= c_s
                if resolved.any():
                    diag["max_ratio"] = max(diag["max_ratio"], float(np.max(r_s[resolved])))
                new = lam_s[p_s]
                slope = (new - cur) / h
                cur, s, pick = new, s_new, p_s
                if pending:
                    pending = {step: values for step, values in pending.items() if step > s}
                h = min(2.0 * h, 0.5)
            else:
                diag["rejected_steps"] += 1
                if s_new < 1.0 and len(pending) < 16:
                    pending[s_new] = lam_s
                h *= 0.5
    kd = np.sqrt(lam_T[pick].astype(complex))
    status = resolved & np.isfinite(kd) & (kd.real > 0) & (kd.imag >= -1e-9 * np.abs(kd))
    # Cf. Bhaumik & Cox (2026), Eq. 6. SRipple uses exp(i*k*x-i*w*t),
    # so positive Im(k) gives amplitude loss in Np/m.
    v = np.where(status, w / kd.real, np.nan)
    att = np.where(status, kd.imag, np.nan)
    if not amplitudes:
        return v, None, att, status, diag
    amp = _amplitudes(sys_d, VRT[:, pick], VLT[:, pick], Bd, kd, source_direction)
    for s_ in SENSORS:
        amp[s_] = np.where(status, amp[s_], np.nan)
    return v, amp, att, status, diag


@dataclass
class ElasticReference:
    """Cached trapped elastic eigenpairs for repeated damping-only runs
    (e.g. inversion for dp/ds with fixed geometry, velocities and densities).
    Built by ``elastic_reference``; ``compute_modes(..., reference=ref)``
    checks that the elastic profile, mesh, frequencies and search band match
    the key and raises ValueError otherwise. Only the selected eigenpairs are
    stored (not the full spectrum)."""

    key: tuple
    system: _System
    selections: list


def _search_band(profile: SeabedProfile, vmin_factor: Optional[float], vmax: Optional[float]):
    if vmin_factor is not None:
        vmin_factor = _positive_scalar(vmin_factor, "vmin_factor")
    # No fixed physical speed cutoff by default: retain all resolved positive-k roots.
    factor = np.finfo(float).eps if vmin_factor is None else vmin_factor
    vmin = factor * (
        min(profile.vs_min, profile.water.sound_speed)
        if profile.water is not None
        else profile.vs_min
    )
    vmax = profile.halfspace.vs * (1.0 - 1e-8) if vmax is None else _positive_scalar(vmax, "vmax")
    if not (np.isfinite(vmax) and vmax > vmin):
        raise ValueError(
            f"vmax ({vmax}) must be finite and exceed the lower search bound ({vmin:.6g})"
        )
    return vmin, vmax


def _reference_key(profile, f, mesh, vmin, vmax, *, requested_vmax, damping=0.0):
    base = profile if profile.frequency_dependent else profile.elastic()
    key = (base, mesh, float(f.max()), tuple(float(x) for x in f), float(vmin), float(vmax))
    # Equal limits on the input profile need not stay equal after dispersion.
    if profile.frequency_dependent:
        return key + (float(damping), None if requested_vmax is None else float(requested_vmax))
    return key


def _check_frequencies(frequencies) -> np.ndarray:
    # Check each original value before array coercion can turn True into
    # 1 Hz or silently discard an imaginary part from a complex scalar.
    try:
        f = np.array([_positive_scalar(v, "frequencies") for v in frequencies], dtype=float)
    except TypeError as exc:
        raise ValueError(
            "frequencies must be a non-empty 1-D array of positive finite values"
        ) from exc
    if not f.size:
        raise ValueError("frequencies must be a non-empty 1-D array of positive finite values")
    return f


@controlled
def elastic_reference(
    profile: SeabedProfile,
    frequencies: Iterable[float],
    mesh: Optional[MeshOptions] = None,
    vmin_factor: Optional[float] = None,
    vmax: Optional[float] = None,
    control=None,
    *,
    damping: float = 0.0,
    n_jobs: int = 1,
) -> ElasticReference:
    """Calculate reusable elastic eigenpairs for a model and mesh.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic layered solids, with optional inviscid water; depth z is
        positive downward from the seabed/free surface.
    frequencies : array_like, shape (nf,)
        Positive finite frequencies f in Hz. Omega=2*pi*f is angular frequency
        in rad/s. Input order and repeated frequencies are preserved.
    mesh : MeshOptions, optional
        Default: None. The first PMDL element is min(0.5 m, 0.05 min(Vs)/max(f)).
        Pass MeshOptions() to reproduce the previous fixed 0.5 m setting.
        Depth-element and half-space discretization controls. More refinement
        generally costs more time and memory.
    vmin_factor : float or None, optional
        Default: None.
        Optional positive lower elastic-search speed factor relative to min(Vs,
        water sound speed). None imposes no fixed physical lower cutoff.
    vmax : float or None, optional
        Default: None.
        Upper elastic-search speed, m/s. None follows the frequency-resolved half-space
        Vs with a small guard. Metadata preserves the request and resolved limits.
    control : RunControl or None, optional
        Default: None.
        Optional progress, cancellation and cooperative time limit; None adds no
        external control.
    
    n_jobs : int, optional
        Number of independent frequency workers. Defaults to one. Set BLAS
        to one thread per worker before importing NumPy for timing studies.
    damping : float, optional
        Default 0.0. Reference loss ratio used for
        materials without dp/ds. Pass the same value to compute_modes.
        Causal references depend on loss, since dispersion depends on Q;
        references cannot be reused after changing dp/ds, fallback or f_ref.

    Returns
    -------
    ElasticReference
        Cacheable eigenpair/reference object, not the final damped result.
    
    Notes
    -----
    Precompute the trapped elastic eigenpairs that seed the damped
    continuation; reuse them with ``compute_modes(..., reference=ref)`` while
    only the damping changes (measured about 20% faster per damped run in the
    second code review; the complex target solve remains).
    """
    f = _check_frequencies(frequencies)
    damping = _damping_ratio(damping)
    mesh = _resolve_mesh(profile, f, mesh)
    upper, geometry = _mesh_design(profile, f, mesh, damping)
    requested_vmax = vmax
    vmin, vmax = _search_band(profile, vmin_factor, vmax)
    if (
        isinstance(n_jobs, (bool, np.bool_))
        or not isinstance(n_jobs, (int, np.integer))
        or n_jobs < 1
    ):
        raise ValueError("n_jobs must be a positive integer")
    varying = profile.frequency_dependent
    unique = list(dict.fromkeys(f))
    if varying:

        def resolve(fi):
            resolved = profile.at_frequency(fi, damping)
            lo, hi = _search_band(resolved, vmin_factor, requested_vmax)
            return _assemble(resolved.elastic(), upper, mesh, geometry=geometry), lo, hi

        first_system, lo0, hi0 = resolve(unique[0])
    else:
        first_system = _assemble(profile.elastic(), upper, mesh, geometry=geometry)

    def select(fi):
        if varying:
            system, lo, hi = (first_system, lo0, hi0) if fi == unique[0] else resolve(fi)
        else:
            system, lo, hi = first_system, vmin, vmax
        return _elastic_selection(system, fi, lo, hi)

    if n_jobs > 1 and len(unique) > 1:
        with ThreadPoolExecutor(max_workers=int(n_jobs)) as pool:
            selected = dict(zip(unique, pool.map(contextual_task(select), unique)))
    else:
        selected = {fi: select(fi) for fi in unique}
    return ElasticReference(
        _reference_key(
            profile, f, mesh, vmin, vmax, requested_vmax=requested_vmax, damping=damping
        ),
        first_system,
        [selected[fi] for fi in f],
    )


def legacy_search_band(profile: SeabedProfile) -> dict:
    """Keyword arguments reproducing the 0.1.7 default search band,
    ``compute_modes(p, f, **legacy_search_band(p))``: vmin_factor 0.7 and
    vmax = halfspace.vs - 1 m/s. From 0.1.8 the default admits slower modes and
    modes up to 1e-8 below the half-space Vs, so mode counts and column indices
    can differ from 0.1.7 at some frequencies."""
    return {"vmin_factor": 0.7, "vmax": profile.halfspace.vs - 1.0}


def _validate_mode_controls(
    source_direction,
    warn_weak_decay,
    damped_solver,
    frequencies,
    damping,
    vmin_factor,
    n_jobs,
    continuation_min_step,
    continuation_max_solves,
):
    """Validate the solver and continuation controls before constructing a mesh."""
    _check_psv_source(source_direction)
    if not isinstance(warn_weak_decay, (bool, np.bool_)):
        raise ValueError("warn_weak_decay must be True or False")
    if damped_solver not in ("auto", "dense", "sparse", "reduced"):
        raise ValueError("damped_solver must be auto, dense, sparse or reduced")
    f = _check_frequencies(frequencies)
    if vmin_factor is not None:
        _positive_scalar(vmin_factor, "vmin_factor")
    if (
        not isinstance(n_jobs, (int, np.integer))
        or isinstance(n_jobs, (bool, np.bool_))
        or n_jobs < 1
    ):
        raise ValueError("n_jobs must be a positive integer")
    continuation_min_step = _positive_scalar(continuation_min_step, "continuation_min_step")
    if continuation_min_step > 1:
        raise ValueError("continuation_min_step must be in (0, 1]")
    continuation_max_solves = _integer_count(continuation_max_solves, "continuation_max_solves", 0)
    return f, _damping_ratio(damping), continuation_min_step, continuation_max_solves


def _solver_diagnostics(rows):
    """Separate deliberate dense selection from a numerical rejection."""
    used = np.array([r[-1].get("reduced_used", 0) for r in rows], int)
    sparse = np.array([r[-1].get("sparse_used", 0) for r in rows], int)
    return {
        "solver_used": np.where(used, "reduced", np.where(sparse, "sparse", "dense")),
        **{
            key: np.array([r[-1].get(key, np.nan) for r in rows])
            for key in ("coupling_ratio", "roundoff_gap_ratio")
        },
        "max_damping_used": np.array([r[-1]["max_damping_used"] for r in rows]),
        "reduced_used": used,
        "reduced_fallback_reason": np.array(
            [r[-1].get("reduced_fallback_reason", "") for r in rows], dtype="U40"
        ),
    }


def _assemble_mode_rows(f, res):
    """Pad each frequency to the widest mode row and collect solver diagnostics."""
    nm = max((len(r[0]) for r in res), default=0)
    vel = np.full((len(f), nm), np.nan)
    att = np.full((len(f), nm), np.nan)
    trk = np.ones((len(f), nm), bool)
    rank = np.full((len(f), nm), np.nan)
    amp = {s: np.full((len(f), nm), np.nan) for s in SENSORS}
    diag = {
        k: np.zeros(len(f), int)
        for k in ("eig_solves", "rejected_steps", "n_elastic", "n_failed", "near_real_discarded")
    }
    diag["max_ratio"] = np.zeros(len(f))
    for i, (v, a, al, st, dg) in enumerate(res):
        vel[i, : len(v)] = v
        att[i, : len(v)] = al
        trk[i, : len(v)] = st
        rank[i, : len(v)] = np.arange(len(v))
        for k_ in ("eig_solves", "rejected_steps", "n_elastic", "max_ratio", "near_real_discarded"):
            diag[k_][i] = dg[k_]
        diag["n_failed"][i] = int((~st).sum())
        if a is not None:
            for s in SENSORS:
                amp[s][i, : len(v)] = a[s]
    diag.update(_solver_diagnostics(res))
    diag["sparse_fallback_reason"] = np.array(
        [r[-1].get("sparse_fallback_reason", "") for r in res], dtype="U40"
    )
    for key in ("sparse_used", "sparse_fallback", "sparse_stages", "ramp_reuses"):
        diag[key] = np.array([r[-1].get(key, 0) for r in res], int)
    diag["effective_vmax_by_frequency"] = np.array([r[-1]["vmax"] for r in res])
    return vel, att, trk, rank, amp, diag


@controlled
def compute_modes(
    profile: SeabedProfile,
    frequencies: Iterable[float],
    mesh: Optional[MeshOptions] = None,
    vmin_factor: Optional[float] = None,
    vmax: Optional[float] = None,
    amplitudes: bool = True,
    n_jobs: int = 1,
    damping: float = 0.0,
    strict: bool = False,
    reference: Optional[ElasticReference] = None,
    continuation_min_step: float = 1.0 / 8192,
    continuation_max_solves: int = 160,
    control=None,
    source_direction: str = "vertical",
    damped_solver: str = "auto",
    warn_weak_decay: bool = True,
) -> ModalResult:
    """Calculate trapped P-SV modes on one specified depth mesh.
    
    Parameters
    ----------
    warn_weak_decay : bool, optional
        Warn once about modes with a half-space decay ratio below 0.65.
        This is a mesh sensitivity screen. Values are preserved in all cases.
        Set False for intermediate meshes with separate convergence checks.
    damped_solver : {"auto", "dense", "sparse", "reduced"}, optional
        Default "auto" screens damped trials by conditioning, modal
        coupling and spectral separation at each frequency. Both reduced
        paths check selected eigenvalues against the original pencil. Failures retry
        with dense QZ. Elastic calculations remain dense. Inspect solver_used,
        coupling_ratio, roundoff_gap_ratio and reduced_fallback_reason in
        diagnostics. Missing scores mean a check was not reached or its
        value was nonfinite. Explicit "reduced"
        requests the guarded trial for any nonzero damping. It solves a
        standard eigenproblem after factoring
        the scaled coefficient of squared wavenumber. It retries uncertain
        frequencies with dense QZ. See reduced_used and reduced_fallback_reason.
        Explicit "dense" solves the complete damped spectrum. Experimental
        "sparse" corrects isolated elastic seeds by two-sided inverse iteration.
        Ambiguous frequencies revert to dense. Check sparse_used and
        sparse_fallback in diagnostics. sparse_fallback_reason records the
        first rejection at each frequency (empty if no fallback occurred).
        sparse_stages counts local stages. eig_solves counts dense solves.
        ramp_reuses counts exact repeat spectra reused within a frequency.
        Use dense for final scientific comparisons.
    source_direction : {'vertical', 'radial'}, optional
        Unit point force normal to the surface (default) or inline along +x.
        Changes excitation coefficients and predominant picks only. These
        P-SV modes exclude SH and full finite-offset interference.
    profile : SeabedProfile
        Isotropic layered solids, with optional inviscid water; depth z is
        positive downward from the seabed/free surface.
    frequencies : array_like, shape (nf,)
        Positive finite frequencies f in Hz. Omega=2*pi*f is angular frequency
        in rad/s. Input order and repeated frequencies are preserved.
    mesh : MeshOptions, optional
        Default: None. The first PMDL element is min(0.5 m, 0.05 min(Vs)/max(f)).
        Changing max(f) may change the result at a shared frequency. For subsets
        of a 60 Hz sweep use MeshOptions.for_profile(profile, [60.],
        design_frequency_hz=60.) in every call. MeshOptions() alone fixes
        the first length at 0.5 m but leaves the design frequency automatic.
        Depth-element and half-space discretization controls. More refinement
        generally costs more time and memory.
    vmin_factor : float or None, optional
        Default: None.
        Optional positive lower elastic-search speed factor relative to min(Vs,
        water sound speed). None imposes no fixed physical lower cutoff.
    vmax : float or None, optional
        Default: None.
        Upper elastic-search speed, m/s. None follows the frequency-resolved half-space
        Vs with a small guard. Metadata preserves the request and resolved limits.
    amplitudes : bool, optional
        Default: True.
        True computes all supported sensor coefficients in the shared solve;
        False skips target eigenvectors/coefficient comparisons.
    n_jobs : int, optional
        Default: 1.
        Positive number of frequency worker threads. Use one BLAS thread per
        worker to avoid excessive threading.
    damping : float, optional
        Default: 0.0.
        Nonnegative dimensionless fallback D for materials without explicit
        dp/ds. Per-material P/S ratios override it. Modal solvers default to 0;
        synthesis requires explicit ratios or a scalar for unspecified solids.
        Use zero for elastic material.
    strict : bool, optional
        Default: False.
        True raises on unresolved numerical failures; False returns explicit
        failed slots/diagnostics. A returned partial result is not a passed
        accuracy check.
    reference : ElasticReference or None, optional
        Default: None.
        Reusable elastic eigenpairs matching this model, mesh, frequency order
        and search band. None computes a reference as needed.
    continuation_min_step : float, optional
        Default: 1.0 / 8192.
        Smallest dimensionless damping-continuation step in (0,1]; default
        1/8192.
    continuation_max_solves : int, optional
        Default: 160.
        Maximum intermediate continuation trials per frequency, including
        reused spectra. This does not control spatial mesh refinement.
    control : RunControl or None, optional
        Default: None.
        Optional progress, cancellation and cooperative time limit; None adds no
        external control.
    
    Returns
    -------
    ModalResult
        Phase velocity c=omega/Re(k) (m/s), attenuation alpha=Im(k) (Np/m), and optional sensor Hankel-coefficient magnitudes. Arrays have shape (nf, local rank); empty/unresolved slots are NaN.
    """
    strict = _boolean(strict, "strict")
    amplitudes = _boolean(amplitudes, "amplitudes")
    f, damping, continuation_min_step, continuation_max_solves = _validate_mode_controls(
        source_direction,
        warn_weak_decay,
        damped_solver,
        frequencies,
        damping,
        vmin_factor,
        n_jobs,
        continuation_min_step,
        continuation_max_solves,
    )
    damped = profile.max_damping(damping) > 0
    mesh = _resolve_mesh(profile, f, mesh)
    upper, geometry = _mesh_design(profile, f, mesh, damping)
    varying = profile.frequency_dependent and damped
    requested_vmax = vmax
    vmin, vmax = _search_band(profile, vmin_factor, vmax)
    sys_ = (
        None
        if varying
        else _assemble(
            profile if damped else profile.elastic(),
            upper,
            mesh,
            damping if damped else 0.0,
            geometry=geometry,
        )
    )
    selections = [None] * len(f)
    if reference is not None and reference.key != _reference_key(
        profile, f, mesh, vmin, vmax, requested_vmax=requested_vmax, damping=damping
    ):
        raise ValueError(
            "reference does not match this profile's elastic part, mesh, frequencies or search band"
        )
    if damped:
        if reference is not None:
            sys_e, selections = reference.system, reference.selections
        else:
            sys_e = (
                None if varying else _assemble(profile.elastic(), upper, mesh, geometry=geometry)
            )

    def task(i):
        checkpoint(
            "frequency_started",
            frequency=float(f[i]),
            index=unique_position[i],
            count=len(indices),
            input_index=int(i),
            requested_rows=len(f),
        )
        local_system = sys_
        local_elastic = sys_e if damped else None
        local_min, local_max = vmin, vmax
        if varying:
            resolved = profile.at_frequency(float(f[i]), damping)
            local_system = _assemble(resolved, upper, mesh, damping, geometry=geometry)
            local_elastic = _assemble(resolved.elastic(), upper, mesh, geometry=geometry)
            local_min, local_max = _search_band(resolved, vmin_factor, requested_vmax)
        # at_frequency has already applied material overrides and the
        # Kelvin-Voigt frequency ratio. Never clip or change the material.
        loss = (resolved if varying else profile).max_damping(damping)
        if damped:
            value = _solve_with_fallback(
                local_elastic,
                local_system,
                f[i],
                local_min,
                local_max,
                amplitudes,
                selection=selections[i],
                source_direction=source_direction,
                h_min=continuation_min_step,
                max_solves=continuation_max_solves,
                damped_solver=damped_solver,
            )
        else:
            value = _solve_one(sys_, f[i], vmin, vmax, amplitudes, source_direction)
        value[-1]["max_damping_used"] = loss
        value[-1]["vmax"] = local_max
        if varying:
            value[-1]["n_dof"] = local_system.K2.shape[0]
        checkpoint(
            "frequency_finished",
            frequency=float(f[i]),
            index=unique_position[i],
            count=len(indices),
            input_index=int(i),
            requested_rows=len(f),
        )
        return value

    # Each distinct frequency has the same mesh and physical inputs. Solve it
    # once, then restore the requested order and duplicate rows.
    first = {}
    for i, fi in enumerate(f):
        first.setdefault(float(fi), i)
    indices = list(first.values())
    unique_position = {i: j for j, i in enumerate(indices)}
    if n_jobs > 1:
        with ThreadPoolExecutor(n_jobs) as ex:
            unique_results = list(ex.map(contextual_task(task), indices))
    else:
        unique_results = [task(i) for i in indices]
    by_frequency = dict(zip(first, unique_results))
    res = [by_frequency[float(fi)] for fi in f]
    vel, att, trk, rank, amp, diag = _assemble_mode_rows(f, res)
    diag["mesh"] = mesh
    diag["mesh_design_frequency_hz"] = upper
    diag["n_dof"] = 0 if varying else sys_.K2.shape[0]
    if varying:
        diag["n_dof_by_frequency"] = np.array([r[-1]["n_dof"] for r in res], int)
        diag["n_dof"] = int(diag["n_dof_by_frequency"].max())
    if strict and diag["n_failed"].any():
        bad = f[diag["n_failed"] > 0]
        raise RuntimeError(
            f"damped mode continuation unresolved at {len(bad)} frequencies (first: {bad[:5]} Hz)"
        )
    if not amplitudes:
        amp = {}
    result = ModalResult(
        f,
        vel,
        amp,
        profile,
        n_dof=diag["n_dof"],
        attenuation=att,
        tracking_ok=trk,
        elastic_rank=rank,
        diagnostics=diag,
        run_metadata=build_run_metadata(
            profile,
            "compute_modes",
            damping=float(damping),
            source_direction=source_direction,
            vmin_factor=vmin_factor,
            vmax=requested_vmax,
            effective_vmax_by_frequency=diag["effective_vmax_by_frequency"].tolist(),
            amplitudes=bool(amplitudes),
            n_jobs=int(n_jobs),
            strict=bool(strict),
            mesh=mesh,
            damped_solver=damped_solver,
            continuation_min_step=float(continuation_min_step),
            continuation_max_solves=continuation_max_solves,
            elastic_reference_used=damped and reference is not None,
            unique_frequency_count=len(first),
            requested_frequency_count=len(f),
        ),
    )
    if warn_weak_decay:
        weak = result.weakly_decaying()
        if weak.any():
            i, j = np.argwhere(weak)[0]
            warnings.warn(
                f"Weak half-space decay in {weak.sum()} mode sample(s). "
                f"First at {f[i]:.12g} Hz, column {j} (zero-based). "
                "Phase velocity and attenuation may depend on the mesh. "
                "Inspect result.weakly_decaying() and verify with compute_modes_auto "
                "or a finer mesh. Values have been retained.",
                UserWarning,
                stacklevel=3,
            )
    return result


@controlled
def convergence_check(
    profile: SeabedProfile,
    frequencies: Iterable[float],
    mesh: Optional[MeshOptions] = None,
    damping: float = 0.0,
    vmin_factor: Optional[float] = None,
    vmax: Optional[float] = None,
    control=None,
) -> dict:
    """Compare separate solid, water and half-space mesh refinements.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic layered solids, with optional inviscid water; depth z is
        positive downward from the seabed/free surface.
    frequencies : array_like, shape (nf,)
        Positive finite frequencies f in Hz. Omega=2*pi*f is angular frequency
        in rad/s. Input order and repeated frequencies are preserved.
    mesh : MeshOptions, optional
        Default: None. The first PMDL element is min(0.5 m, 0.05 min(Vs)/max(f)).
        Changing max(f) may change the result at a shared frequency. For subsets
        of a 60 Hz sweep use MeshOptions.for_profile(profile, [60.],
        design_frequency_hz=60.) in every call. MeshOptions() alone fixes
        the first length at 0.5 m but leaves the design frequency automatic.
        Depth-element and half-space discretization controls. More refinement
        generally costs more time and memory.
    damping : float, optional
        Default: 0.0.
        Nonnegative dimensionless fallback D for materials without explicit
        dp/ds. Per-material P/S ratios override it. Modal solvers default to 0;
        synthesis requires explicit ratios or a scalar for unspecified solids.
        Use zero for elastic material.
    vmin_factor : float or None, optional
        Default: None.
        Optional positive lower elastic-search speed factor relative to min(Vs,
        water sound speed). None imposes no fixed physical lower cutoff.
    vmax : float or None, optional
        Default: None.
        Upper elastic-search speed, m/s. None follows the frequency-resolved half-space
        Vs with a small guard. Metadata preserves the request and resolved limits.
    control : RunControl or None, optional
        Default: None.
        Optional progress, cancellation and cooperative time limit; None adds no
        external control.
    
    Returns
    -------
    dict
        Numerical comparison results; see the returned diagnostics and failure flags.
    
    Notes
    -----
    Separate discretization checks for one profile: the solution with
    ``mesh`` is compared with runs that refine one control at a time
    (sediment and water elements x1.5, water elements x2, first PMDL element
    halved, four more PMDL elements). Modes are matched per frequency by a
    one-to-one assignment in complex k (not by column index); a match needs
    a relative distance below 1% in k.
    
    Failures are reported, never hidden. The result has
      * ``base``: n_dof, per-frequency ``n_elastic`` and ``n_failed``;
      * one entry per variant with per-frequency arrays ``max_rel_kr``,
        ``max_rel_alpha_over_k`` (alpha difference relative to |k|),
        ``max_abs_alpha`` (Np/m), ``compared`` (base modes compared),
        ``unmatched`` (resolved base modes without a match), ``extra``
        (resolved variant modes without a base partner), ``n_failed``
        (variant failures), and the overall maxima ``max_rel_kr_all`` etc.;
        error entries are NaN at frequencies with nothing to compare;
      * ``frequency_valid``: each row requires at least one matched mode,
        no extra or unmatched modes and no failed continuations in any run.
      * ``valid``: True when every requested frequency meets these matching
        checks. Inspect the error magnitudes separately for your accuracy target.
    A small eigenpair residual alone does not establish continuum accuracy;
    use this to check that the reported digits are converged for the case
    at hand, with alpha tolerances suited to the application (absolute
    ``max_abs_alpha`` times the propagation distance bounds the amplitude
    error in nepers).
    """
    from scipy.optimize import linear_sum_assignment

    f = _check_frequencies(frequencies)
    nf = len(f)
    mesh = _resolve_mesh(profile, f, mesh)
    base = compute_modes(
        profile,
        f,
        mesh,
        vmin_factor,
        vmax,
        amplitudes=False,
        damping=damping,
        damped_solver="dense",
    )
    out = {
        "frequency": f,
        "base": {
            "n_dof": base.n_dof,
            "n_elastic": base.diagnostics["n_elastic"].copy(),
            "n_failed": base.diagnostics["n_failed"].copy(),
        },
    }
    epw_w = mesh.water_elements_per_wavelength or mesh.elements_per_wavelength
    variants = {
        "elements_x1.5": replace(
            mesh,
            elements_per_wavelength=1.5 * mesh.elements_per_wavelength,
            water_elements_per_wavelength=1.5 * epw_w,
        ),
        "water_elements_x2": replace(mesh, water_elements_per_wavelength=2.0 * epw_w),
        "pml_first_length_half": replace(mesh, pml_first_length=0.5 * mesh.pml_first_length),
        "n_pml_plus4": replace(mesh, n_pml=mesh.n_pml + 4),
    }
    kb = base.complex_wavenumber
    frequency_valid = base.diagnostics["n_failed"] == 0
    total_compared = 0
    for name, opt in variants.items():
        if name == "water_elements_x2" and profile.water is None:
            continue
        r = compute_modes(
            profile,
            f,
            opt,
            vmin_factor,
            vmax,
            amplitudes=False,
            damping=damping,
            damped_solver="dense",
        )
        kv = r.complex_wavenumber
        e_re, e_im, e_abs = (np.full(nf, np.nan) for _ in range(3))
        compared, unmatched, extra = (np.zeros(nf, int) for _ in range(3))
        for i in range(nf):
            a = kb[i][np.isfinite(kb[i])]
            b = kv[i][np.isfinite(kv[i])]
            if len(a) == 0 or len(b) == 0:
                unmatched[i], extra[i] = len(a), len(b)
                continue
            d = np.abs(a[:, None] - b[None, :]) / np.abs(a)[:, None]
            rr, cc = linear_sum_assignment(d)
            good = d[rr, cc] < 1e-2
            compared[i] = int(good.sum())
            unmatched[i] = len(a) - compared[i]
            extra[i] = len(b) - compared[i]
            if good.any():
                aa, bb = a[rr[good]], b[cc[good]]
                e_re[i] = float(np.max(np.abs(bb.real / aa.real - 1)))
                e_im[i] = float(np.max(np.abs(bb.imag - aa.imag) / np.abs(aa)))
                e_abs[i] = float(np.max(np.abs(bb.imag - aa.imag)))
        n_failed = r.diagnostics["n_failed"].copy()
        mx = lambda a: float(np.nanmax(a)) if np.isfinite(a).any() else np.nan
        out[name] = {
            "n_dof": r.n_dof,
            "max_rel_kr": e_re,
            "max_rel_alpha_over_k": e_im,
            "max_abs_alpha": e_abs,
            "compared": compared,
            "unmatched": unmatched,
            "extra": extra,
            "n_failed": n_failed,
            "max_rel_kr_all": mx(e_re),
            "max_rel_alpha_over_k_all": mx(e_im),
            "max_abs_alpha_all": mx(e_abs),
        }
        frequency_valid &= (n_failed == 0) & (unmatched == 0) & (extra == 0) & (compared > 0)
        total_compared += int(compared.sum())
    out["frequency_valid"] = frequency_valid
    out["valid"] = bool(frequency_valid.all())
    if total_compared == 0:
        out["reason"] = "no modes compared (empty search band or every continuation unresolved)"
    elif not out["valid"]:
        out["reason"] = (
            "At least one frequency has no comparison, failed continuations or different "
            "mode sets. Inspect frequency_valid, compared, n_failed, unmatched and extra."
        )
    return out
