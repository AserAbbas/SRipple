# Surface synthetic records: conventions and checks

Choose a vertical force, a radial force along the line (+x), or a transverse force perpendicular to it (+y). An outward radial receiver is positive away from the source. See the [inline force example](../RADIAL_SOURCE.md). See [transverse records](LOVE_AND_TRANSVERSE.md) for the +y convention.

For the physical difference between an inline receiver and an inline force, see [Lellouch et al. (2024), Eq. 1](https://doi.org/10.1029/2023GL105885). Their modal expression concerns Rayleigh waves on land. Applying it alone would omit parts of the full point-force response.

This section describes the retained vertical-point-force calculation.
The source is a unit vertical point force at the seabed/free surface. The
horizontal Fourier response solves displacement/traction continuity through
isotropic solid layers with outgoing/decaying P and SV half-space waves. A
bounded reflection recursion prevents growing exponentials in thick layers.
Water loading is the same pressure-free, homogeneous inviscid-water boundary
condition as the existing exact solver. A stable rationalization removes the
high-wavenumber subtraction in the half-space impedance.

With time dependence exp(-i omega t), surface Fourier responses are Gxz, Gzz
and pressure Kw Gzz. Angular integration of an axisymmetric vertical force gives

- uz(r) = integral k Gzz(k) J0(kr) dk / (2 pi).
- ur(r) = integral i k Gxz(k) J1(kr) dk / (2 pi), positive outward.
- err(r) = d ur / dr, using J1'(x) = J0(x) - J1(x)/x.
- p(r) = integral k Kw(k) Gzz(k) J0(kr) dk / (2 pi).

These are point-force Green responses; no source waveform or time derivative
has been applied yet. Analytic near-field terms are subtracted and added back:
Az=1/[2 mu (1-beta)], Ar=-beta Az, beta=(vs/vp)^2, with complex material speeds.
The corresponding static radial/vertical transforms are Ar/(2 pi r) and
Az/(2 pi r). Radial strain has static term -Ar/(2 pi r^2). A second radial
high-k term is regularized with 1/(k^2+a^2) and transformed using K0/K1.
Pressure's 1/k tail uses the exact transform pi/2 [H0(z)-Y0(z)] and a stable
large-z expansion. Layer effects decay in the high-k limit; shallow/thin layers
may still need long integration ranges and are subject to the work limit.

Pole-region spacing, tail range and tail spacing are refined separately. Every
requested component/observable must stabilize; units are never pooled into one
scale. Each observable uses a small floor of 1e-6 times its own maximum to avoid
division by exact nodes. A finite gauge is [ur(r+L/2)-ur(r-L/2)]/L, checked as
that difference during refinement. Passing endpoint checks alone is insufficient
near cancellation. The tolerance is a refinement criterion, not a rigorous
absolute error bound. Selected tighter repeats are optional additional evidence.

The sampled real force uses S(f)=integral F(t) exp(+i 2 pi f t) dt. DC and
Nyquist are zero. Active positive bins are integrated; inactive bins remain
zero. Velocity/acceleration multiply by (-i 2 pi f) or its square; strain rate
uses the first derivative. Inverse FFT includes the continuous-transform 1/dt
normalization. Source timing is already present in the complex spectrum and
is not applied again. Force is normalized to the requested sampled peak in N
following bandlimiting; the dashed requested curve can differ from the used
curve. Exact used samples, not a callable name alone, define custom sources.

Records are periodic in T. Hysteretic material damping, finite-band filtering
and source truncation can produce pre-arrival/tail content. Increasing T and
bandwidth, inspecting the actual source, and checking record stability remain
necessary for a particular experiment. Version 0.1.15 adds transverse horizontal point forces and SH/Love modes as
described in LOVE_AND_TRANSVERSE.md. Arbitrary buried sources and general
source/receiver azimuths remain outside this release.
