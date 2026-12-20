# SRipple method references

Please cite this implementation as follows.

> Abbas, Aser (2026). *SRipple* (Version 0.5.0) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25410573](https://doi.org/10.5281/zenodo.25410573)

Include the references relevant to your analysis. The equation numbers below refer to the linked works. The code comments identify where SRipple changes a convention or implements a separate numerical step.

**Rayleigh waves on land** · Cite [Bhaumik and Cox (2026), Eqs. 7–8](https://arxiv.org/abs/2611.19591) for selecting the predominant Rayleigh mode from vertical surface motion under a vertical force.

**Scholte waves under water** · Cite **Abbas (2026), SRipple v0.5.0**, for the coupled water–solid calculation and the choice of predominant mode for each sensor. This applies to both vertical and inline forces.

**Other sensors and forces** · Cite SRipple for the extensions to radial motion, strain, pressure and inline excitation. [Lellouch et al. (2024), Eq. 1](https://doi.org/10.1029/2023GL105885) describe directional factors for Rayleigh waves on land.

## Modes and material damping

- **Thin layers and predominant modes** — [Bhaumik & Cox (2026), *Extracting Damping Ratio and Shear Wave Velocity through Joint Inversion of Rayleigh Wave Attenuation and Phase Velocity Data*](https://arxiv.org/abs/2611.19591), preprint. Equations 1–3 and 5 describe the solid matrices and eigenproblem. Equations 6–8 relate complex wavenumber to velocity, attenuation and the predominant vertical Rayleigh mode. The solid discretization and treatment of the half-space also draw on the numerical approach in Mrinal Bhaumik’s [PM_Inv v1.0.0](https://github.com/mrinalbhaumik/Predominant-Mode-Inversion) (2026). In `tlm.py`, SRipple couples the solid to water and uses left and right eigenvectors to compute a coefficient for each sensor. A large coefficient indicates strong excitation and reception of a mode. The amplitude at a particular distance also depends on spreading, decay and interference.
- **Layered solutions** — [Haskell (1953), *The dispersion of surface waves on multilayered media*](https://doi.org/10.1785/BSSA0430010017), *Bulletin of the Seismological Society of America*, 43, 17–34. Sections 2 and 9 give the P–SV and SH wave solutions. SRipple uses those continuity conditions for the layer boundaries. See [Waveforms and array processing](#waveforms-and-array-processing) for the impedance recursion. The wave bases, boundary matching and Love-wave root search appear in `continuum.py`, `exact.py` and `love.py`.
- **Kelvin–Voigt** — [Langdon, Elegbe and McAleavey (2015), Eq. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4503392/) give the spring and dashpot shear law. SRipple applies the constitutive form to both constrained and shear moduli with the exp(−iωt) sign convention. [Material damping](DAMPING_MODELS.md) derives the viscosity from each reference loss ratio and checks bulk passivity.
- **Constant Q** — [Kjartansson (1979), *Constant Q-wave propagation and attenuation*](https://doi.org/10.1029/JB084iB09p04737), *Journal of Geophysical Research*, 84, 4737–4748, Eqs. 18 and 21–26. In `profile.py`, this option treats the input speeds as phase speeds at the reference frequency. The default layer loss law instead applies a complex factor to each storage modulus. A scalar fallback uses a third convention. See [Material laws](DAMPING_MODELS.md) before comparing equal numerical damping inputs.

For the outgoing wave exp(i k x − i ω t), SRipple reports phase velocity ω/Re(k) in m/s and amplitude attenuation Im(k) in Np/m. A positive attenuation α reduces the plane-wave amplitude by exp(−α x). Convert signs before comparing with a paper that uses the opposite time convention.

## Water and sensors

The water and sediment move together in the direction normal to the seabed. A vertical force can excite several modes of this coupled system. The same mode can produce strong vertical motion and weak radial motion at the seabed. [Ikeda et al. (2015), Figure 7](https://hdl.handle.net/2433/196863) compare horizontal and vertical Rayleigh-wave response to a vertical force on land. The frequencies at which the dominant mode changes can differ between the two components. Consequently, which mode has the largest coefficient can depend on the quantity measured.

### Water–seabed boundary conditions

SRipple represents water by acoustic pressure and the solid by displacement. Take depth $z$ positive downward, pressure positive in compression, and normal stress positive in tension. For free modes at a horizontal interface, the boundary conditions are

$$
\sigma_{zz}=-p,\qquad \sigma_{xz}=0,\qquad
u_z^{\mathrm{water}}=u_z^{\mathrm{solid}}.
$$

The thin-layer solver stores the fluid unknown with the sign of tensile normal stress, opposite to the physical pressure defined here. This reverses both coupling entries. The solver reports the magnitude of the pressure coefficient. Recovering complex pressure would require undoing both this sign and the wavenumber scaling. The time-domain pressure uses the separate physical Green function.

An inviscid fluid can slide along the seabed. It transmits normal pressure and carries no shear stress. With harmonic motion, the fluid momentum equation gives $\partial p/\partial z=\rho_w\omega^2 u_z^{\mathrm{solid}}$ at the seabed. The acoustic pressure perturbation vanishes at the water surface.

* [Carcione et al. (2018), Sections 2–3 and Eq. 6](https://doi.org/10.1093/gji/ggy262) give the acoustic momentum equation and interface conditions. Their acoustic normal stress equals $-p$ in this notation. We also use their Eq. 9 for a separate test of Scholte wave speed and attenuation when water is deep enough that the surface has negligible influence. That equation assumes two half-spaces. The finite water layer in SRipple retains the free surface.
* [Dong et al. (2021), Eqs. 11–14](https://doi.org/10.3390/jmse9080840) show a water layer above layered sediment. Equation 13 specifies zero pressure at the sea surface. Their global stiffness formulation differs from SRipple's discretization.
* [Voss and Stammberger, Eq. 1 and the interface equations above it](https://www.mat.tuhh.de/forschung/rep/rep151.pdf) give a displacement–pressure finite-element formulation with asymmetric coupling blocks for an eigenfrequency problem. SRipple fixes frequency and solves for squared wavenumber. Signs and density factors depend on the normal direction, pressure definition and equation scaling.

In the modal solver (tlm.py), _System.operator couples the fluid and solid. The assembly removes the pressure degree of freedom at the water surface.

### Where the coefficient comes from

At a fixed angular frequency, write the scaled SRipple matrix as $T(k)=A-k^2 B$, with $B=-K_2$. A mode occurs where $T(k_j)$ is singular. For a simple, isolated, nonzero pole, let $r_j$ and $\ell_j$ denote the right and left eigenvectors. Let $f$ represent a unit vertical seabed force and $d_s(k)$ be a row that selects the measured quantity in the scaled variables.

[Beyn (2012), Theorem 2.4, Eqs. 5–6](https://doi.org/10.1016/j.laa.2011.03.030) gives the inverse matrix near a simple pole. Written for arbitrary eigenvector normalization, the residue of the sensor response is

$$
\operatorname{Res}_{k=k_j}\{d_s(k)T(k)^{-1}f\}
=\frac{(d_s(k_j)r_j)(\ell_j^H f)}
{\ell_j^H T'(k_j)r_j}.
$$

The cylindrical wavenumber integral supplies a factor $k_j$. Since $T'(k_j)=-2k_j B$, the two wavenumber factors cancel. Taking the magnitude gives the coefficient used for ranking modes, up to common transform constants,

$$
C_{s,j}=\frac{|d_s(k_j)r_j|\,|\ell_j^H f|}{2|\ell_j^H B r_j|}.
$$

The superscript H denotes conjugate transpose. The first numerator factor describes the receiver. The second describes how strongly the force excites the mode. The denominator removes the arbitrary scaling of the eigenvectors. [B. Wu et al. (2025), Eqs. 1–2](https://doi.org/10.1093/gji/ggae367) illustrate the cylindrical integral and the source and receiver factors for Rayleigh waves. Applying the general residue formula to SRipple's coupled matrix is the step specific to this implementation.

### What each channel means

Define $S_j=|\ell_j^H f|/(2|\ell_j^H B r_j|)$. The components below are seabed entries of SRipple's **scaled** eigenvector. See the _amplitudes and sensor_amplitude functions in tlm.py.

| Channel | Magnitude used to rank modes | Interpretation |
|---|---|---|
| uz | $S_j\,\lvert r_z\rvert$ | Vertical displacement of the solid |
| ux | $S_j\,\lvert k_j\rvert\,\lvert r_x\rvert$ | Radial displacement. The wavenumber restores the relative scaling between displacement components. |
| p | $S_j\,\lvert r_p\rvert$ | Acoustic pressure on the water side of the seabed. Undefined on dry land. |
| exx | $\lvert k_j\rvert C_{ux,j}$ | Inline strain for local plane-wave propagation along the gauge |

[Zhu and Popovics (2006), paragraphs 7–12](https://doi.org/10.1029/2006GL026068) compare pressure and particle motion at a fluid–solid interface. [Liang et al. (2022), text before Eq. 19 and Eqs. 19–20](https://doi.org/10.3390/s22145344) describe pressure mode shapes. A hydrophone above the bed requires the pressure at its actual depth. A velocity recording requires the time derivative of displacement.

For a straight inline gauge of length $L$, SRipple multiplies the strain coefficient by $\left|\sin(k_jL/2)/(k_jL/2)\right|$. [Hubbard et al. (2022), Eqs. 9–11 and 24–29](https://doi.org/10.3390/s22124589) derive spatial averaging and the displacement difference across a gauge. Their spatial frequency is in cycles per metre. SRipple uses radians per metre and evaluates the factor at complex wavenumber for damped modes.

**Near-field limitation.** Compare modes within a single channel at a given frequency. The ranking omits propagation distance, geometric spreading, differential attenuation and interference. For a cylindrical field the radial derivative also depends on distance. To predict average inline strain at a particular offset, compute the complex displacement at both gauge ends, subtract and divide by the gauge length before taking the magnitude. A single mode coefficient cannot establish which mode dominates a field record.

### Source direction and measured component

[Lellouch, Shimony and Sinitsyn (2024), Eq. 1](https://doi.org/10.1029/2023GL105885) separate the force direction from the measured component for Rayleigh waves on land. With a vertical force, a mode’s vertical response contains the vertical surface eigenfunction twice. Its radial response contains one vertical and one radial factor. Dividing the radial coefficient by the vertical coefficient cancels the common source factor. The result equals the magnitude of the radial-to-vertical surface displacement ratio for that mode, when the vertical coefficient is nonzero. The paper also includes propagation to the receiver. SRipple's ranking uses coefficients before propagation.

In Synthetic Simulation, a vertical impact can generate outward radial motion on both sides of the source. A horizontal force along the receiver line is a different experiment. SRipple supports all three point-force directions. The P–SV coefficients above assume a vertical source. For [inline excitation](RADIAL_SOURCE.md), replace the vertical projection in the numerator by the magnitude of the horizontal left eigenvector entry divided by the wavenumber magnitude. The transverse source has its own solver.

### Numerical check

The independent state-space calculation in tests/_state_space_reference.py integrates the response around each supplied pole. It obtains fluid pressure using the water-layer impedance. The 12 fixed-seed profiles in tests/test_independent_randomized.py include six with water. At 6 and 18 Hz, the test checks the four channels where defined against a relative tolerance of 0.5%. The two calculations share the inline strain approximation. Agreement tests the calculated coefficients at those poles. It cannot establish that every mode was found or predict which arrival dominates a recording.

## Waveforms and array processing

### From the half-space to a receiver

For synthetic records, cite SRipple for the implementation. [Kennett and Kerry (1979)](https://doi.org/10.1111/j.1365-246X.1979.tb06779.x) describe how reflections and transmissions determine the response of a layered half-space. [Kennett (1980)](https://doi.org/10.1111/j.1365-246X.1980.tb04299.x) shows how to integrate that response to obtain seismograms. The optional theoretical mode calculation is separate.

1. **Start with the half-space.** At each frequency and horizontal wavenumber, `synthetics.py` computes the impedance of the deep solid. For coupled P and SV motion, a two-by-two matrix $Z$ relates horizontal and vertical displacement $u$ to traction $t$ through $t=Zu$. Waves can carry energy downward or decay with depth. The displacement and traction columns $U$ and $T$ of those two waves give $Z=TU^{-1}$. See [Jiang et al. (2025), sections 2.1–2.2, Eq. 5](https://doi.org/10.1186/s40623-025-02164-2).
2. **Add one layer at a time.** At the bottom of each layer, match displacement and traction to find the reflected P and SV waves. Account for travel down and back through the full layer, then update $Z$ at its top. Repeat up to the surface. `synthetics._impedance` computes the change from the local half-space response. The reference calculation in `exact.seabed_impedance` forms the updated matrix directly. Jiang et al. use a propagator in Eq. 7 for the same upward update. Their depth-dependent search for dispersion roots is separate from this forced-response calculation.
3. **Calculate the motion at each receiver.** For a vertical point force, `synthetics._surface_response` solves for the surface motion under unit vertical loading, including the water load when present. Wavenumber integration combines the responses with distance-dependent Bessel weights. The source spectrum scales the result at each frequency. An inverse Fourier transform gives the time record. See [inline forces](RADIAL_SOURCE.md) and [transverse forces](docs/LOVE_AND_TRANSVERSE.md) for other source directions.

**Relation to stiffness methods.** [Kausel and Roësset (1981)](https://doi.org/10.1785/BSSA0710061743) relate forces and displacements at both faces of each layer. Eliminating the deeper interface displacements gives an effective stiffness at the surface. SRipple computes this relation by reflection recursion. [Hosten and Castaings (2003)](https://doi.org/10.1016/S0041-624X%2803%2900167-7) discuss the connection between layer stiffness and surface impedance. They use particle velocity where SRipple uses displacement.

### Source, transform and dispersion image

- **Cylindrical response** — [Wu, Shi, Chen & Zhang (2025), *Theoretical investigation of the excitation of leaky modes for multilayered models*](https://doi.org/10.1093/gji/ggae367), *Geophysical Journal International*, 240, 31–45. Section 2.1, Eq. 1 and Fig. 1 explain the cylindrical transform, poles and branch cuts. For a vertical force, `synthetics.py` integrates the response along positive real wavenumbers and treats the large-wavenumber tail separately. The pressure, strain and displacement outputs represent different physical quantities.
- **Ricker pulse** — [Carcione, Gei, Picotti & Botelho (2021), *On the instantaneous frequency and quality factor*](https://doi.org/10.1093/gji/ggab250), *Geophysical Journal International*, 227, 735–745, Eq. 24. In `sources.py`, the user controls the pulse timing. The sampled and band-limited force determines the synthetic record.
- **Plane-wave dispersion image** — [Zywicki & Rix (2005), *Mitigation of near-field effects for seismic surface wave velocity estimation with cylindrical beamformers*](https://doi.org/10.1061/%28ASCE%291090-0241%282005%29131%3A8%28970%29), Eqs. 12–13. In `beamforming.py` the conventional plane-wave estimator uses one spectrum per receiver at each frequency, with optional amplitude normalization. The maximum gives an apparent velocity. The paper also describes a cylindrical estimator, which this function does not implement.

## Interpreting a decomposition

[Tokimatsu & Tamura (1995), *Contribution of Rayleigh and body waves to displacement induced by a vertical point force on a layered elastic half-space*](https://doi.org/10.3130/aijs.60.95_3), *Journal of Structural and Construction Engineering*, 60(476), 95–101, Eq. 15, gives a **combined** elastic body-wave term. Use the elastic contour in `decomposition.py` for that comparison.

For separate P- and SV-associated contributions, SRipple evaluates the jump across each specified cut. The choice of contour can move a contribution between a branch integral and an additional pole, as the contour argument in Wu et al. explains. Report the contour, include additional poles, and add complex displacements before taking magnitudes. The separate terms depend on the path. Their magnitudes cannot be interpreted as fractions of total energy.

The inclined path, quadrature refinement, pole searches and acceptance thresholds are SRipple implementation choices. Check the wavefield diagnostics at every receiver. Successful reconstruction checks the summed displacement. It cannot independently validate each component or an attenuation estimate derived from a weak amplitude gradient.

### Computing small Hankel terms

Version 0.4.3 uses the definitions of SciPy’s [hankel1e](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.hankel1e.html) and [hankel2e](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.hankel2e.html). For the first kind, multiply the scaled value by exp(i z). For the second kind, multiply it by exp(−i z). Here z is the complex wavenumber times distance. SRipple switches to the scaled calculation when the corresponding decay exponent exceeds 600. It also retries nonfinite values on the decaying side. The switch guards against a numerical problem in an exponential tail. It does not truncate the integral or specify an offset for field acquisition.

## Software credits and scope

SRipple uses a Python implementation of the thin-layer calculation. The MATLAB program PM_Inv is a separate work. Its [software citation](https://github.com/mrinalbhaumik/Predominant-Mode-Inversion/blob/main/CITATION.cff) identifies Mrinal Bhaumik as the author. Its [license](https://github.com/mrinalbhaumik/Predominant-Mode-Inversion/blob/main/LICENSE) supplies GNU GPL version 3. SRipple does not distribute the PM_Inv MATLAB files. The choice of GPL version 3 or later for SRipple does not change the license of PM_Inv or any separately installed dependencies.

The references above identify the scientific methods and validation cases. Please credit the methods you use alongside the software version.
