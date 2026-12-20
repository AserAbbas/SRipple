# Surface synthetic records: conventions and checks

Choose a vertical force, a radial force along the array ($+x$), or a transverse force perpendicular to it ($+y$). A radial receiver measures positive motion away from the source. See the [inline force example](../RADIAL_SOURCE.md) and [transverse records](LOVE_AND_TRANSVERSE.md).

For the physical difference between an inline receiver and an inline force, see [Lellouch et al. (2024), Eq. 1](https://doi.org/10.1029/2023GL105885). Their modal expression concerns Rayleigh waves on land. Applying it alone would omit parts of the full point-force response.

## Vertical point force

The source is a unit vertical point force at the ground surface or seabed. SRipple matches displacement and traction across horizontal interfaces. It admits outgoing or decaying P and SV waves in the half-space. The [reflection recursion](../METHODS.md#recursive-surface-impedance) avoids growing exponentials in thick layers. A stable form of the half-space impedance avoids subtracting nearly equal terms at large wavenumbers. A water column adds the pressure response of a homogeneous inviscid fluid with a pressure-free upper surface.

At angular frequency $\omega$, the time factor is $e^{-i\omega t}$. Let $k$ denote horizontal wavenumber and $r$ denote receiver offset. The horizontal and vertical Fourier responses are $G_{xz}$ and $G_{zz}$. The water stiffness $K_w$ converts vertical motion to pressure. The formulas below omit the frequency argument for clarity.

### Motion, strain and pressure

For a vertical point force, integration over azimuth gives Bessel functions of the first kind, $J_0$ and $J_1$. The vertical and outward radial displacement responses per unit force are

$$
u_z(r)=\frac{1}{2\pi}\int_0^\infty kG_{zz}(k)J_0(kr)\mathrm{d}k,
$$

$$
u_r(r)=\frac{i}{2\pi}\int_0^\infty kG_{xz}(k)J_1(kr)\mathrm{d}k.
$$

Point strain follows by differentiating the radial displacement. The derivative of the Bessel function is taken with respect to its argument $x$.

$$
\varepsilon_{rr}(r)=\frac{d u_r}{dr},
\qquad
J_1'(x)=J_0(x)-\frac{J_1(x)}{x}.
$$

For a hydrophone at the seabed, define $G_{pz}(k)=K_w(k)G_{zz}(k)$. The pressure response is

$$
p(r)=\frac{1}{2\pi}\int_0^\infty kG_{pz}(k)J_0(kr)\mathrm{d}k.
$$

These are responses to unit loading. Source weighting and time derivatives enter later.

### Near-field terms

The solver subtracts known terms from the numerical integrand and adds their analytical transforms back to the record. For the top solid, let $V_S$ and $V_P$ be the complex wave speeds and $\mu$ the complex shear modulus. Define

$$
\beta=\left(\frac{V_S}{V_P}\right)^2,
\qquad
A_z=\frac{1}{2\mu(1-\beta)},
\qquad
A_r=-\beta A_z.
$$

| Response | Static contribution |
| --- | --- |
| Vertical displacement | $A_z/(2\pi r)$ |
| Radial displacement | $A_r/(2\pi r)$ |
| Radial strain | $-A_r/(2\pi r^2)$ |

A second radial term uses the factor $1/(k^2+a^2)$, where $a$ sets the wavenumber scale for the subtraction. Its transform uses the modified Bessel functions $K_0$ and $K_1$. The pressure response has a $1/k$ tail. For $z=ar$, the corresponding transform is

$$
\int_0^\infty\frac{J_0(u)}{u+z}\mathrm{d}u
=\frac{\pi}{2}\left[\mathbf{H}_0(z)-Y_0(z)\right].
$$

Here $\mathbf{H}_0$ is the Struve function and $Y_0$ is the Bessel function of the second kind. The calculation uses a stable expansion for large $z$. Thin or shallow layers may require a long integration range even after these corrections.

## Convergence and finite gauges

The solver refines the spacing near poles, the upper integration limit and the spacing in the tail separately. Every requested component or measurement must stabilize. Each uses its own scale. The default floor is $10^{-6}$ times the largest magnitude of that measurement, which prevents division by zero at a node.

For a gauge of length $L$ centred at $r>L/2$, the average strain is

$$
\bar{\varepsilon}_{rr}(r)=\frac{u_r(r+L/2)-u_r(r-L/2)}{L}.
$$

SRipple checks the difference during refinement. When the two endpoint motions nearly cancel, each can appear converged while their difference is still inaccurate. The tolerance measures the change under refinement. A tighter repeat provides an additional check on accuracy.

## Source spectrum and time records

For the real force $F(t)$, SRipple uses the Fourier convention

$$
S(f)=\int_{-\infty}^{\infty} F(t)e^{i2\pi f t}\mathrm{d}t.
$$

The zero-frequency and Nyquist bins are zero. SRipple integrates the active positive frequencies and leaves inactive bins at zero. With $\omega=2\pi f$, the multiplier is $-i\omega$ for velocity or strain rate and $(-i\omega)^2$ for acceleration. The inverse FFT includes the continuous-transform normalization $1/\Delta t$, where $\Delta t$ is the sample interval.

The complex spectrum already includes source timing. After band limiting, the sampled force is normalized to the requested peak in newtons. Compare the dashed requested pulse with the pulse used in the calculation. For custom sources, retain the actual samples for reproducibility.

The record repeats after its duration $T$. Hysteretic damping, finite bandwidth and source truncation can introduce motion before the expected arrival or near the end of the record. Increase $T$ and the bandwidth separately, inspect the source and check whether the arrivals remain stable. These checks also apply to [transverse sources](LOVE_AND_TRANSVERSE.md). SRipple 0.5.2 supports surface acquisition with the force directions described above.
