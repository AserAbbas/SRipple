# SH / Love waves and transverse point-force records - SRipple 0.4.0

## Geometry and conventions

Depth z is positive downward. The time convention is exp(-i omega t); passive
spatial propagation is exp(i k x), so positive Im(k) is attenuation in Np/m.
The horizontal transverse point force acts in +y at (source_x,0,0). Receivers
lie on the x axis at the seabed/free surface and measure +y displacement,
velocity or acceleration. Readings use +y on both sides of the source.
This differs from the outward-radial convention of vertical-source receivers.
Arbitrary azimuths and buried sources/receivers are not implemented.

For a vertical source, transverse response is zero. For the horizontal +y
source and receivers on the perpendicular x line, radial/vertical/pressure
responses are zero by symmetry. The notebook requires the corresponding sensor
group choices rather than implying those zero channels are independent runs.

## SH layers and Love roots

For each solid, the SH state is [u_y, t_yz], with
u_y' = t_yz / mu and t_yz' = (mu k^2 - rho omega^2) u_y.
The same complex shear modulus resolver as the existing library is used.
A decaying half-space state has t_yz = -mu q u_y. For synthetic integration,
q=sqrt(k^2-rho omega^2/mu) uses Re(q)>0 and outgoing limit -i|q|.

Love roots use a stable global interface matrix. Finite-layer even/odd
cosh/sinh bases are regular at q=0 and independent of the arbitrary finite-layer
square-root sign. Bounded exponentials and basis/row scaling avoid growth and
surface-amplitude conditioning problems in buried guides. Inviscid water
applies no SH traction and leaves this boundary problem unchanged.

Elastic roots are bracketed with exact unwrapped elliptical phase advances.
Values are cached during bracketing. A separate subdivided phase calculation
with half-size steps verifies the count and narrow intervals around every
root. This retains the independent phase check without rerunning expensive
subdivisions at every scalar root iteration. `max_modes=None` counts all modes
within phase/interface work limits; explicit integer mode caps remain optional.

Loss continuation solves for signed half-space q_H rather than k. The relation
k^2=q_H^2+rho_H omega^2/mu_H is regular at cutoff. Each common loss step uses
mode-local predictors and Schur-complement corrections, disjoint neighbourhoods
and one-to-one distinct-root checks. Corrector tolerances are tied to actual
neighbour spacing without a floor that can override a close spacing. A second
path with half the maximum loss step verifies branch identity.

Accepted roots must be passive, decay into the half-space and satisfy the
interface residual. A resolved branch with Re(q_H)<=0 is classified nondecaying
and excluded from trapped Love curves; its tracked root remains in diagnostics.
This identifies a non-decaying/leaky-sheet continuation, not an implemented
physical leaky-wave observable. Unresolved paths are separately flagged and
raise in strict mode. `strict=False` permits inspection, not certification.
Near exceptional degeneracies or finite precision, a distinct branch can still
be numerically unresolved; no such branch is silently accepted.

For one low-speed layer, an independent check is
mu_1 alpha sin(alpha h) - mu_h gamma cos(alpha h) = 0,
alpha^2=rho_1 omega^2/mu_1-k^2 and gamma^2=k^2-rho_h omega^2/mu_h.
The sine/cosine form avoids tangent poles. Independent tests also integrate
the first-order SH equations with matrix exponentials and compare elastic
Love mode counts/velocities with disba, including a fast cap over a slow layer.

## Love coefficients and depth shapes

At each accepted pole, the coefficient is |k residue(G_SH)|. It is evaluated
from u(0)^2 / [2 integral mu(z) u(z)^2 dz], without complex conjugation. The
half-space tail and finite-layer integrals are analytic, and an independently
sampled composite Gauss calculation checks the integral. This avoids taking
surface-admittance differences when a buried mode has tiny surface motion.
The legacy option name `derivative_rtol` is retained for API compatibility;
it now controls the residue-integral agreement check. Cauchy residues provide
an additional independent test on representative modes.

The largest coefficient ranks Love contributions at that frequency, not the
complete finite-offset record. Temporal derivatives multiply all modes at one
frequency by the same omega factor. Velocity and attenuation highlight the
same selected Love rank. Relative depth shapes use interface-matched fields,
including stable evaluation of very small surface displacement.

L0, L1, etc. are local elastic Love ranks, not guaranteed branch identities
across different frequencies. Numerical checks are not probabilities or
material-parameter uncertainty. Love shapes show relative solid transverse
displacement, normalized by its maximum over the selected depth grid. They
include the decaying half-space tail and preserve traction/displacement
continuity. They are not absolute source-driven displacement amplitudes.

## Complete transverse point-force response

A physical horizontal point force has both SH and P-SV projections in the
horizontal Fourier plane. Along the perpendicular receiver line its transverse
Green response is

G_tt(r) = (1 / 2 pi) integral_0^infinity k [
    G_L(k) J1(kr)/(kr) + G_SH(k) (J0(kr)-J1(kr)/(kr)) ] dk.

G_L is the longitudinal surface P-SV compliance for a horizontal Fourier
traction, including the existing exact water loading. Angular projector
identities are checked by independent numerical angular integration. The
static high-k subtraction restores the transverse Cerruti term
(1-nu)/(2 pi mu r) (with complex material equivalents). The exact top homogeneous SH response is also removed from the numerical
integrand. Its SH angular projection is restored as
[exp(i ks r) - expm1(i ks r)/(i ks r)] / (2 pi mu r), evaluated by a series
when ks*r is small. The remaining SH contrast term decays exponentially at
large k. Pole spacing, geometric tail panels and tail range are checked
separately with sample/time limits. Only requested
transverse components and excited source bins are calculated.

Dropping G_L would describe a projected SH part, not the full point-force
response. Water does not change Love roots, but it can change this P-SV part.
The finite-distance record includes body waves, near field, interference and
geometrical spreading. Love-only predominant coefficients and array-image
maxima can therefore differ. Models without Love modes can still give valid
transverse records. Source bandlimiting, Fourier periodicity and record-length
checks from SIMULATION_NOTES.md continue to apply.

## Primary references

- [CPS surface-wave dispersion and eigenfunction methods](https://www.eas.slu.edu/eqc/eqc_cps/TUTORIAL/RDOC/index.html):
  SH/P-SV separation, free/decaying boundaries and low-velocity-zone issues.
- [Kielczynski (2018), direct Love-wave problem in viscoelastic guides](https://doi.org/10.1016/j.apm.2017.09.013):
  complex wavenumbers giving phase velocity and spatial attenuation.
- [Surface horizontal-point-source SH and in-plane decomposition, section 2.2.1](https://academic.oup.com/gji/article/226/1/270/6174674):
  supports the angular decomposition. This release remains isotropic elastic/
  viscoelastic and does not implement that article's poroelastic extension.

No code from the supplied MATLAB archive is incorporated into this release.
