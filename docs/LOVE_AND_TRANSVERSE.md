# SH / Love waves and transverse point-force records

## Geometry and conventions

Depth $z$ increases downward from the ground surface or seabed. With the time factor $e^{-i\omega t}$ and the spatial factor $e^{ikx}$, a wave travelling in the positive $x$ direction decays when $\mathrm{Im}(k)>0$. The attenuation coefficient is $\mathrm{Im}(k)$ in Np/m.

The transverse point force acts along $+y$, perpendicular to the vertical plane through the receiver line. Transverse receivers measure displacement, velocity or acceleration along $+y$ on both sides of the source. Radial receivers point away from the source.

For transverse waveforms, place the force and receivers at the ground surface, at the seabed or within the solid. In **Synthetic Simulation**, set `SOURCE_DIRECTION = "transverse"` and use transverse sensors. Set `SOURCE_DEPTH_M` and each group’s `depth_m` to zero at the interface or to positive depths in metres. A source and receiver can share a horizontal position if their depths differ. A transverse force in water is unsupported. See [sources and receivers at depth](../DEPTH.md).

A vertical force produces zero transverse motion along this line. For a transverse force, radial motion, vertical motion and pressure vanish on the line by symmetry. The notebook offers the sensor groups that can record a response.

## SH layers and Love roots

A horizontally polarized shear (SH) wave moves the solid in the $y$ direction. At each depth, SRipple tracks transverse displacement $u_y$ and shear traction $t_{yz}$. For density $\rho$, complex shear modulus $\mu$, angular frequency $\omega$ and horizontal wavenumber $k$, the two depth equations are

$$
\frac{d u_y}{dz}=\frac{t_{yz}}{\mu},
\qquad
\frac{d t_{yz}}{dz}=(\mu k^2-\rho\omega^2)u_y.
$$

In the half-space, the decaying solution satisfies

$$
t_{yz}=-\mu q u_y,
\qquad
q=\sqrt{k^2-\frac{\rho\omega^2}{\mu}}.
$$

For waveform integration, SRipple chooses the root with $\mathrm{Re}(q)>0$. For an outgoing propagating wave in the lossless limit, $q=-i\lvert q\rvert$.

The Love-wave solver matches displacement and traction at the interfaces. In each finite layer, it uses even and odd hyperbolic basis functions that remain regular at $q=0$ and independent of the square-root sign. Bounded exponentials and scaling of the basis functions and matrix rows keep the calculation stable when motion is concentrated in a buried layer. Inviscid water transmits no SH traction, so it leaves this boundary problem unchanged.

Elastic roots are bracketed with exact unwrapped elliptical phase advances.
Values are cached during bracketing. A separate subdivided phase calculation
with half-size steps verifies the count and narrow intervals around every
root. This retains the independent phase check without rerunning expensive
subdivisions at every scalar root iteration. `max_modes=None` counts all modes
within phase/interface work limits; explicit integer mode caps remain optional.

As damping increases, the solver follows the signed half-space root $q_H$. The subscript $H$ denotes the half-space. The relation

$$
k^2=q_H^2+\frac{\rho_H\omega^2}{\mu_H}
$$

remains regular at cutoff. Each loss step uses a predictor for each mode, a Schur-complement correction and separate search intervals. The tolerance follows the spacing between adjacent roots. The solver checks that each mode has a distinct root and repeats the calculation with half the maximum loss step to verify branch identity.

Accepted roots must be passive, decay into the half-space and satisfy the interface conditions within tolerance. A resolved branch with $\mathrm{Re}(q_H)\leq 0$ stays in the diagnostics and is excluded from trapped Love-wave curves. Such a continuation does not give a physical leaky-wave observable. Near a degeneracy, finite precision can prevent the solver from distinguishing two branches. Strict mode raises an error for unresolved paths. Use `strict=False` to inspect them.

For an independent check, consider one low-speed layer of thickness $h$ over the half-space. Define the vertical wavenumber $\alpha$ in the layer and the decay constant $\gamma$ in the half-space by

$$
\alpha^2=\frac{\rho_1\omega^2}{\mu_1}-k^2,
\qquad
\gamma^2=k^2-\frac{\rho_H\omega^2}{\mu_H}.
$$

The Love-wave dispersion equation is

$$
\mu_1\alpha\sin(\alpha h)
=\mu_H\gamma\cos(\alpha h).
$$

This form avoids the poles of the tangent function. Independent tests also integrate the first-order SH equations with matrix exponentials and compare elastic Love-mode counts and phase velocities with `disba`, including a fast cap over a slow layer.

## Love coefficients and depth shapes

For a Love mode at a simple pole $k_j$, let $u_j(z)$ be its transverse displacement. The coefficient used for ranking is

$$
C_j=\left|k_j\mathrm{Res}_{k=k_j}G_{\mathrm{SH}}(k)\right|
=\left|\frac{u_j(0)^2}{2\int_0^\infty \mu(z)u_j(z)^2\mathrm{d}z}\right|.
$$

The square inside the integral uses no complex conjugation. SRipple takes the magnitude after evaluating the ratio. It evaluates the layer integrals and half-space tail analytically, then checks the integral using composite Gauss quadrature. This avoids subtracting nearly equal surface admittances when a buried mode produces very little surface motion. The setting `derivative_rtol` controls agreement between the two integrals. Independent tests also compute residues by contour integration.

The largest coefficient identifies the strongest Love contribution before propagation to a particular receiver. At one frequency, each time derivative multiplies every mode by the same factor $-i\omega$, so the ranking stays the same. The phase velocity and attenuation plots highlight the same mode.

The labels $L_0,L_1,\ldots$ give the elastic rank at each frequency. A rank can change branch as frequency changes. Numerical checks describe convergence and branch resolution. They do not quantify uncertainty in the material properties.

Depth shapes show transverse displacement normalized by its maximum magnitude over the selected depth grid. They preserve continuity of displacement and traction across interfaces and include the decaying half-space tail. Recovering absolute displacement also requires the source and propagation response.

## Transverse point-force response at the surface

A horizontal point force excites both the SH and the coupled P–SV systems. Let $r$ be the receiver offset, $G_L(k)$ the longitudinal surface compliance including any water loading, and $G_{\mathrm{SH}}(k)$ the SH compliance. At a fixed frequency, the angular weights for the transverse component are

$$
W_L(x)=\frac{J_1(x)}{x},
\qquad
W_{\mathrm{SH}}(x)=J_0(x)-\frac{J_1(x)}{x},
$$

where $x=kr$ and $J_0$ and $J_1$ are Bessel functions of the first kind. The weighted response is

$$
F_t(k,r)=G_L(k)W_L(kr)
+G_{\mathrm{SH}}(k)W_{\mathrm{SH}}(kr).
$$

Integrating over wavenumber gives the transverse displacement per unit force,

$$
G_{tt}(r)=\frac{1}{2\pi}\int_0^\infty k F_t(k,r)\mathrm{d}k.
$$

Independent numerical integration over azimuth checks the weights. The static large-wavenumber correction restores the transverse Cerruti term $(1-\nu)/(2\pi\mu r)$, where $\nu$ is Poisson’s ratio. SRipple uses the complex material equivalents for a damped solid.

The solver also removes the homogeneous SH response of the top material from the numerical integrand. With $k_S$ the shear wavenumber of that material and $\xi=i k_S r$, it restores the following contribution analytically.

$$
\frac{1}{2\pi\mu r}\left(e^\xi-\frac{e^\xi-1}{\xi}\right)
$$

A series avoids cancellation for small $\lvert \xi\rvert$. The remaining SH contrast decays exponentially at large $k$. For the split real-axis calculation, SRipple checks pole spacing, tail spacing and tail range separately. Nonzero source or receiver depth, or any zero P- or S-wave damping ratio, selects the adaptive contour. It computes only the requested components and excited frequencies.

Water can change $G_L$ even though it leaves the Love roots unchanged. A finite-offset record also includes body waves, near-field terms, interference and geometric spreading. A model with no trapped Love modes can therefore produce a transverse record. The [source and time-record checks](SIMULATION_NOTES.md) apply here as well.

## Primary references

- [CPS surface-wave dispersion and eigenfunction methods](https://www.eas.slu.edu/eqc/eqc_cps/TUTORIAL/RDOC/index.html):
  SH/P-SV separation, free/decaying boundaries and low-velocity-zone issues.
- [Kielczynski (2018), direct Love-wave problem in viscoelastic guides](https://doi.org/10.1016/j.apm.2017.09.013):
  complex wavenumbers giving phase velocity and spatial attenuation.
- [Surface horizontal-point-source SH and in-plane decomposition, section 2.2.1](https://academic.oup.com/gji/article/226/1/270/6174674):
  supports the angular decomposition. This release remains isotropic elastic/
  viscoelastic and does not implement that article's poroelastic extension.

No code from the supplied MATLAB archive is incorporated into this release.
