# SRipple method references

SRipple calculates synthetic records from the response of the layered ground to a point force. It uses **recursive surface impedance** to account for the layers and **wavenumber integration** to calculate the motion at each receiver. The result includes body waves and surface waves. You can generate the records with `RUN_MODAL_REFERENCE = False`.

Cite the software version you used.

> Abbas, Aser (2026). *SRipple* (Version 0.5.1) [Computer software]. GitHub preview. Zenodo (all versions). [https://doi.org/10.5281/zenodo.25410572](https://doi.org/10.5281/zenodo.25410572)

Choose references by result. If you generated seismograms and computed a dispersion image, use the rows for those two results. Cite the mode-selection method only if you also used it.

| What you report | What to cite |
| --- | --- |
| [Synthetic records](#synthetic-waveform-generation) | [Kennett and Kerry (1979)](https://doi.org/10.1111/j.1365-246X.1979.tb06779.x) for reflections and transmissions and [Kennett (1980)](https://doi.org/10.1111/j.1365-246X.1980.tb04299.x) for integration to obtain seismograms. [Jiang et al. (2025), Eqs. 5 and 7](https://doi.org/10.1186/s40623-025-02164-2) describe the underlying impedance relations. |
| [Material damping](#material-damping) and [water loading](#fluid-solid-coupling) | Cite the damping law you used. For a water layer, see [Carcione et al. (2018)](https://doi.org/10.1093/gji/ggy262) for the interface conditions and [Dong et al. (2021)](https://doi.org/10.3390/jmse9080840) for the free surface. |
| [Dispersion image from an array](#dispersion-image) | [Zywicki and Rix (2005), beamforming](https://doi.org/10.1061/%28ASCE%291090-0241%282005%29131%3A8%28970%29) for plane and cylindrical steering. |
| [Theoretical Rayleigh curves on land](#theoretical-dispersion-and-attenuation) | [Bhaumik and Cox (2026)](https://arxiv.org/abs/2611.19591) for the solid thin-layer calculation. Their Eqs. 7–8 apply to [predominant-mode selection](#predominant-mode-selection) for vertical motion under a vertical force. |
| [Scholte modes or sensor-specific coefficients](#sensor-specific-modal-coefficients) | Abbas (2026), SRipple, for the coupled water–solid implementation and extensions to pressure, radial motion, inline strain and inline excitation. |
| [Wavefield decomposition](#wavefield-decomposition) | [Tokimatsu and Tamura (1995)](https://doi.org/10.3130/aijs.60.95_3) for the combined elastic body-wave term and [Wu et al. (2025)](https://doi.org/10.1093/gji/ggae367) for the contour interpretation. Identify the SRipple procedure used to separate P and SV contributions. |

<span id="waveforms-and-array-processing"></span>

## Synthetic waveform generation

### From the half-space to a receiver

Consider two receivers at different distances from the same source. The layers respond in the same way to a given frequency and horizontal wavenumber. What changes is how those responses combine at each receiver. SRipple separates these two parts of the calculation.

### Recursive surface impedance

**Start with the half-space.** At each frequency and horizontal wavenumber, `synthetics.py` starts with the solid half-space beneath the deepest layer. For coupled P and SV motion, a two-by-two matrix $Z$ relates horizontal and vertical displacement $u$ to traction $t$ through $t=Zu$. Waves can carry energy downward or decay with depth. The displacement and traction columns $U$ and $T$ of those two waves give $Z=TU^{-1}$. See [Jiang et al. (2025), sections 2.1–2.2, Eq. 5](https://doi.org/10.1186/s40623-025-02164-2).

**Carry the response upward.** At the top of the half-space, the impedance describes the traction needed for a given displacement. Once SRipple adds the lowest layer, the updated impedance describes that layer and everything beneath it. Repeating this step gives the response of the whole solid profile at the ground surface or seabed.

### Reflection and transmission

At each interface, the displacement and traction must match on the two sides. A downgoing compressional (P) wave can return as a P wave or a vertically polarized shear (SV) wave. The same conversion is possible for an incident SV wave. The conditions at the interface account for energy transmitted into the material below.

Following the reflection approach of [Kennett and Kerry (1979)](https://doi.org/10.1111/j.1365-246X.1979.tb06779.x), `synthetics._impedance` computes the reflected waves at the bottom of a layer, accounts for travel down and back through it, and uses the result to update $Z$ at the top. The reference calculation in `exact.seabed_impedance` forms the updated matrix directly. [Jiang et al. (2025), Eq. 7](https://doi.org/10.1186/s40623-025-02164-2) express the upward update with a propagator matrix. SRipple uses reflection coefficients for this step. Their search for dispersion roots is a separate calculation.

**Relation to stiffness methods.** [Kausel and Roësset (1981)](https://doi.org/10.1785/BSSA0710061743) relate forces and displacements at both faces of each layer. Eliminating the deeper interface displacements gives an effective stiffness at the surface. SRipple computes this relation by reflection recursion. [Hosten and Castaings (2003)](https://doi.org/10.1016/S0041-624X%2803%2900167-7) discuss the connection between layer stiffness and surface impedance. They use particle velocity where SRipple uses displacement.

### Source and receiver response

For a vertical point force, `synthetics._surface_response` adds the water load when present and solves for the surface displacement under a unit vertical force. The result gives vertical and radial displacement and, under water, seabed pressure. A vertical force can produce radial motion. Changing the direction of the force changes the problem. See [inline forces](RADIAL_SOURCE.md) and [transverse forces](docs/LOVE_AND_TRANSVERSE.md) for the horizontal source calculations.

<span id="source-transform-and-dispersion-image"></span>

### Wavenumber integration and time records

For a vertical point force, SRipple weights each wavenumber by a Bessel function that depends on receiver distance. Vertical motion uses $J_0(kr)$ and radial motion uses $J_1(kr)$, where $r$ is the offset and $k$ is the horizontal wavenumber. The calculation sums the **complex** responses, so waves can reinforce or cancel one another. SRipple multiplies the result by the source spectrum and applies an inverse Fourier transform to obtain the time record. [Kennett (1980)](https://doi.org/10.1111/j.1365-246X.1980.tb04299.x) describes the Fourier–Bessel integration for theoretical seismograms.

- **Cylindrical response** — [Wu, Shi, Chen & Zhang (2025), *Theoretical investigation of the excitation of leaky modes for multilayered models*](https://doi.org/10.1093/gji/ggae367), *Geophysical Journal International*, 240, 31–45. Section 2.1, Eq. 1 and Fig. 1 explain the cylindrical transform, poles and branch cuts. For a vertical force, `synthetics.py` integrates the response along positive real wavenumbers and treats the large-wavenumber tail separately. The pressure, strain and displacement outputs represent different physical quantities.
- **Ricker pulse** — [Carcione, Gei, Picotti & Botelho (2021), *On the instantaneous frequency and quality factor*](https://doi.org/10.1093/gji/ggab250), *Geophysical Journal International*, 227, 735–745, Eq. 24. In `sources.py`, the user controls the pulse timing. The sampled and band-limited force determines the synthetic record.

### Dispersion image

The image is calculated from the receiver records. A peak shows the speed that best aligns the recorded waves at that frequency. Several waves can contribute to the peak, especially near the source.

[Zywicki and Rix (2005)](https://doi.org/10.1061/%28ASCE%291090-0241%282005%29131%3A8%28970%29) describe plane and cylindrical beamforming. At frequency $f$ and trial speed $c$, set $x_j=2\pi f r_j/c$ for positive horizontal source distance $r_j$. With the $e^{-i\omega t}$ convention, SRipple uses the phase $\phi_j=x_j$ for plane steering and $\phi_j=\arg H_0^{(1)}(x_j)$ for cylindrical steering. Step 6 uses cylindrical steering by default. Direct calls to `fdbf_power` retain the plane default for compatibility.

$$
P(f,c)=\left|\sum_j w_j A_j e^{-i\phi_j}\right|^2
$$

Here $A_j$ is the complex spectrum divided by its magnitude when normalization is on, or the original spectrum otherwise. Missing and zero samples do not contribute. SRipple applies $w_j=1$ by default or $w_j=\sqrt{r_j}$ with `IMAGE_WEIGHTING = "sqrt"`. Thus a trace at 80 m has twice the weight of one at 20 m. Steering removes phase only. The square-root option acts on individual traces before summation. Normalization of the plotted power at each frequency leaves the peak speed unchanged.

The order-zero Hankel phase is a scalar reference for the image. It does not model every component of a point force or remove interference from body waves and other modes. The peak is an apparent speed. Neither setting changes the simulated records.

<span id="modes-and-material-damping"></span>

## Material damping

Damping affects the response as waves travel through each layer. The [material damping guide](DAMPING_MODELS.md) gives the equations and explains how to compare models at the same reference frequency.

- **Hysteretic damping** keeps the storage and loss moduli constant at positive frequencies. This is the Python API default. Extending this law over the entire spectrum gives a noncausal response.
- **Kelvin–Voigt** — [Langdon, Elegbe and McAleavey (2015), Eq. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4503392/) give the spring and dashpot shear law. SRipple applies the constitutive form to both constrained and shear moduli with the $e^{-i\omega t}$ sign convention. [Material damping](DAMPING_MODELS.md) derives the viscosity from each reference loss ratio and checks bulk passivity.
- **Constant Q** — [Kjartansson (1979), *Constant Q-wave propagation and attenuation*](https://doi.org/10.1029/JB084iB09p04737), *Journal of Geophysical Research*, 84, 4737–4748, Eqs. 18 and 21–26. In `profile.py`, this option treats the input speeds as phase speeds at the reference frequency. The Synthetic Simulation notebook uses this model by default with a reference frequency of 20 Hz.

<span id="water-and-sensors"></span>

## Fluid-solid coupling

The water and the sediment move together in the direction normal to the seabed. The force needed to move the seabed therefore depends on the water column above it. In the waveform calculation, `exact.water_stiffness` gives the water load that enters the vertical part of the surface impedance.

### Water–seabed boundary conditions

SRipple represents water by acoustic pressure and the solid by displacement. Take depth $z$ positive downward, pressure positive in compression, and normal stress positive in tension. For free modes at a horizontal interface, the boundary conditions are

$$
\sigma_{zz}=-p,\qquad \sigma_{xz}=0,\qquad
u_z^{\mathrm{water}}=u_z^{\mathrm{solid}}.
$$

An inviscid fluid can slide along the seabed. It transmits normal pressure and carries no shear stress. With harmonic motion, the fluid momentum equation gives $\partial p/\partial z=\rho_w\omega^2 u_z^{\mathrm{solid}}$ at the seabed. The acoustic pressure perturbation vanishes at the water surface.

* [Carcione et al. (2018), Sections 2–3 and Eq. 6](https://doi.org/10.1093/gji/ggy262) give the acoustic momentum equation and interface conditions. Their acoustic normal stress equals $-p$ in this notation. We also use their Eq. 9 for a separate test of Scholte wave speed and attenuation when water is deep enough that the surface has negligible influence. That equation assumes two half-spaces. The finite water layer in SRipple retains the free surface.
* [Dong et al. (2021), Eqs. 11–14](https://doi.org/10.3390/jmse9080840) show a water layer above layered sediment. Equation 13 specifies zero pressure at the sea surface. Their global stiffness formulation differs from SRipple's discretization.
* [Voss and Stammberger, Eq. 1 and the interface equations above it](https://www.mat.tuhh.de/forschung/rep/rep151.pdf) give a displacement–pressure finite-element formulation with asymmetric coupling blocks for an eigenfrequency problem. SRipple fixes frequency and solves for squared wavenumber. Signs and density factors depend on the normal direction, pressure definition and equation scaling.

**In the optional modal calculation**, `tlm._System.operator` couples the fluid and solid and removes the pressure degree of freedom at the water surface. The thin-layer solver stores the fluid unknown with the sign of tensile normal stress, opposite to the physical pressure defined here. This reverses both coupling entries. The solver reports the magnitude of the pressure coefficient. Recovering complex pressure would require undoing both this sign and the wavenumber scaling. The time-domain pressure uses the separate physical Green function.

## Theoretical dispersion and attenuation

The theoretical calculation asks which waves can propagate freely in the profile at each frequency. Each mode has its own complex wavenumber. These curves help interpret the dispersion image. The waveform solver can run independently of them.

For a wave travelling in the positive $x$ direction, SRipple uses the factor $e^{i(kx-\omega t)}$. Write the complex wavenumber as $k=k_r+i\alpha$. Its real part determines phase velocity $c$. Its imaginary part gives the spatial attenuation coefficient $\alpha$.

$$
c=\frac{\omega}{\mathrm{Re}(k)},
\qquad
\alpha=\mathrm{Im}(k).
$$

Phase velocity is in m/s and attenuation is in Np/m. For a plane wave with $\alpha>0$, the amplitude decreases with distance according to

$$
A(x)=A(0)e^{-\alpha x}.
$$

This expression describes material attenuation. A point-source record also includes geometric spreading and interference. Check the sign convention before comparing wavenumbers with a paper that uses the opposite time factor.

- **Thin layers** — [Bhaumik & Cox (2026), *Extracting Damping Ratio and Shear Wave Velocity through Joint Inversion of Rayleigh Wave Attenuation and Phase Velocity Data*](https://arxiv.org/abs/2611.19591), preprint. Equations 1–3 and 5 describe the solid matrices and eigenproblem. Equation 6 relates complex wavenumber to phase velocity and attenuation. The solid discretization and treatment of the half-space also draw on the numerical approach in Mrinal Bhaumik’s [PM_Inv v1.0.0](https://github.com/mrinalbhaumik/Predominant-Mode-Inversion) (2026).
- **Layered solutions** — [Haskell (1953), *The dispersion of surface waves on multilayered media*](https://doi.org/10.1785/BSSA0430010017), *Bulletin of the Seismological Society of America*, 43, 17–34. Sections 2 and 9 give the P–SV and SH wave solutions. SRipple uses those continuity conditions for the layer boundaries. See [Synthetic waveform generation](#synthetic-waveform-generation) for the impedance recursion. The wave bases, boundary matching and Love-wave root search appear in `continuum.py`, `exact.py` and `love.py`.

## Predominant-mode selection

At each frequency, SRipple ranks the available modes by the magnitude of their response coefficient for the chosen source and sensor. It reports the phase velocity and attenuation of the highest-ranked mode.

**Rayleigh waves on land.** For a vertical force and vertical surface motion, [Bhaumik and Cox (2026), Eqs. 7–8](https://arxiv.org/abs/2611.19591) select the mode with the largest theoretical vertical surface amplitude. These equations apply to that selection. A synthetic record includes the contributions of waves that the ranking leaves out.

**Scholte waves and other measurements.** Cite Abbas (2026), SRipple, for the implementation of the coupled water–solid calculation and the sensor-specific ranking. A vertical force can excite several modes of this coupled system. The same mode can produce strong vertical motion and weak radial motion at the seabed. [Ikeda et al. (2015), Figure 7](https://hdl.handle.net/2433/196863) compare horizontal and vertical Rayleigh-wave response to a vertical force on land. The frequencies at which the dominant mode changes can differ between the two components. Consequently, which mode has the largest coefficient can depend on the quantity measured.

## Sensor-specific modal coefficients

In `tlm.py`, SRipple uses left and right eigenvectors to compute a coefficient for each sensor. The coefficient combines how strongly the source excites a mode with how the sensor responds to it. The observed amplitude at a particular distance also depends on propagation and interference.

### Where the coefficient comes from

At a fixed angular frequency, write the scaled SRipple matrix as $T(k)=A-k^2 B$, with $B=-K_2$. A mode occurs where $T(k_j)$ is singular. For a simple, isolated, nonzero pole, let $r_j$ and $\ell_j$ denote the right and left eigenvectors. Let $f$ represent a unit vertical seabed force and let $d_s(k)$ be a row that selects the measured quantity in the scaled variables.

[Beyn (2012), Theorem 2.4, Eqs. 5–6](https://doi.org/10.1016/j.laa.2011.03.030) gives the inverse matrix near a simple pole. Written for arbitrary eigenvector normalization, the residue of the sensor response is

$$
\mathrm{Res}_{k=k_j}\left[d_s(k)T(k)^{-1}f\right]
=\frac{(d_s(k_j)r_j)(\ell_j^H f)}
{\ell_j^H T'(k_j)r_j}.
$$

The cylindrical wavenumber integral supplies a factor $k_j$. Since $T'(k_j)=-2k_j B$, the two wavenumber factors cancel. Taking the magnitude gives the coefficient used for ranking modes, up to common transform constants,

$$
C_{s,j}=\frac{|d_s(k_j)r_j|\cdot|\ell_j^H f|}{2|\ell_j^H B r_j|}.
$$

The superscript $H$ denotes conjugate transpose. The first numerator factor describes the receiver. The second describes how strongly the force excites the mode. The denominator removes the arbitrary scaling of the eigenvectors. [B. Wu et al. (2025), Eqs. 1–2](https://doi.org/10.1093/gji/ggae367) illustrate the cylindrical integral and the source and receiver factors for Rayleigh waves. Applying the general residue formula to SRipple's coupled matrix is the step specific to this implementation.

### What each channel means

Define the common source factor for a vertical force as

$$
S_j=\frac{\lvert\ell_j^H f\rvert}{2\lvert\ell_j^H B r_j\rvert}.
$$

The components below are seabed entries of SRipple's **scaled** eigenvector. See the `_amplitudes` and `sensor_amplitude` functions in `tlm.py`.

| Channel | Magnitude used to rank modes | Interpretation |
|---|---|---|
| `uz` | $S_j \lvert r_z\rvert$ | Vertical displacement of the solid |
| `ux` | $S_j \lvert k_j\rvert \lvert r_x\rvert$ | Radial displacement. The wavenumber restores the relative scaling between displacement components. |
| `p` | $S_j \lvert r_p\rvert$ | Acoustic pressure on the water side of the seabed. Undefined on dry land. |
| `exx` | $\lvert k_j\rvert C_{ux,j}$ | Inline strain for local plane-wave propagation along the gauge |

[Zhu and Popovics (2006), paragraphs 7–12](https://doi.org/10.1029/2006GL026068) compare pressure and particle motion at a fluid–solid interface. [Liang et al. (2022), text before Eq. 19 and Eqs. 19–20](https://doi.org/10.3390/s22145344) describe pressure mode shapes. A hydrophone above the bed requires the pressure at its actual depth. A velocity recording requires the time derivative of displacement.

For a straight inline gauge of length $L$, SRipple multiplies the strain coefficient by the gauge response factor

$$
\left|\frac{\sin(k_jL/2)}{k_jL/2}\right|.
$$

[Hubbard et al. (2022), Eqs. 9–11 and 24–29](https://doi.org/10.3390/s22124589) derive spatial averaging and the displacement difference across a gauge. Their spatial frequency is in cycles per metre. SRipple uses radians per metre and evaluates the factor at complex wavenumber for damped modes.

**Near-field limitation.** Compare modes within a single channel at a given frequency. The ranking omits propagation distance, geometric spreading, differential attenuation and interference. For a cylindrical field the radial derivative also depends on distance. To predict average inline strain at a particular offset, compute the complex displacement at both gauge ends, subtract and divide by the gauge length before taking the magnitude. A single mode coefficient cannot establish which mode dominates a field record.

### Source direction and measured component

[Lellouch, Shimony and Sinitsyn (2024), Eq. 1](https://doi.org/10.1029/2023GL105885) separate the force direction from the measured component for Rayleigh waves on land. With a vertical force, a mode’s vertical response contains the vertical surface eigenfunction twice. Its radial response contains one vertical and one radial factor. Dividing the radial coefficient by the vertical coefficient cancels the common source factor. The result equals the magnitude of the radial-to-vertical surface displacement ratio for that mode, when the vertical coefficient is nonzero. The paper also includes propagation to the receiver. SRipple's ranking uses coefficients before propagation.

In Synthetic Simulation, a vertical impact can generate outward radial motion on both sides of the source. A horizontal force along the receiver line is a different experiment. SRipple supports all three point-force directions. The P–SV coefficients above assume a vertical source. For [inline excitation](RADIAL_SOURCE.md), replace the vertical projection in the numerator by the magnitude of the horizontal left eigenvector entry divided by the wavenumber magnitude. The transverse source has its own solver.

### Numerical check

The independent state-space calculation in `tests/_state_space_reference.py` integrates the response around each supplied pole. It obtains fluid pressure using the water-layer impedance. The 12 fixed-seed profiles in `tests/test_independent_randomized.py` include six with water. At 6 and 18 Hz, the test checks the four channels where defined against a relative tolerance of 0.5%. The two calculations share the inline strain approximation. Agreement tests the calculated coefficients at those poles. It cannot establish that every mode was found or predict which arrival dominates a recording.

<span id="interpreting-a-decomposition"></span>

## Wavefield decomposition

A decomposition asks how much each term contributes to the complex displacement at a particular receiver. This is a different question from ranking modes by their source and sensor coefficients.

[Tokimatsu & Tamura (1995), *Contribution of Rayleigh and body waves to displacement induced by a vertical point force on a layered elastic half-space*](https://doi.org/10.3130/aijs.60.95_3), *Journal of Structural and Construction Engineering*, 60(476), 95–101, Eq. 15, gives a **combined** elastic body-wave term. Use the elastic contour in `decomposition.py` for that comparison.

For separate P- and SV-associated contributions, SRipple evaluates the jump across each specified cut. The choice of contour can move a contribution between a branch integral and an additional pole, as the contour argument in Wu et al. explains. Report the contour, include additional poles, and add complex displacements before taking magnitudes. The separate terms depend on the path. Their magnitudes cannot be interpreted as fractions of total energy.

The inclined path, quadrature refinement, pole searches and acceptance thresholds are SRipple implementation choices. Check the wavefield diagnostics at every receiver. Successful reconstruction checks the summed displacement. It cannot independently validate each component or an attenuation estimate derived from a weak amplitude gradient.

### Computing small Hankel terms

SRipple uses the definitions of SciPy’s [hankel1e](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.hankel1e.html) and [hankel2e](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.hankel2e.html). For the first kind, multiply the scaled value by $e^{iz}$. For the second kind, multiply it by $e^{-iz}$. Here $z=kr$ is the complex wavenumber times distance. SRipple switches to the scaled calculation when the corresponding decay exponent exceeds 600. It also retries nonfinite values on the decaying side. The switch guards against a numerical problem in an exponential tail. It does not truncate the integral or specify an offset for field acquisition.

## Software credits and scope

SRipple uses a Python implementation of the thin-layer calculation. The MATLAB program PM_Inv is a separate work. Its [software citation](https://github.com/mrinalbhaumik/Predominant-Mode-Inversion/blob/main/CITATION.cff) identifies Mrinal Bhaumik as the author. Its [license](https://github.com/mrinalbhaumik/Predominant-Mode-Inversion/blob/main/LICENSE) supplies GNU GPL version 3. SRipple does not distribute the PM_Inv MATLAB files. The choice of GPL version 3 or later for SRipple does not change the license of PM_Inv or any separately installed dependencies.

The references above identify the scientific methods and validation cases. Please credit the methods you use alongside the software version.
