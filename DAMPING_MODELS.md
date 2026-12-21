# Choosing a material damping model

Set `DAMPING_MODEL` in the notebook or `damping_model=` in Python. The Python API defaults to `hysteretic`. Synthetic Simulation defaults to `kjartansson` at 20 Hz. The input list is available as `sripple.DAMPING_MODELS`.

| Name | What stays constant | Meaning of $V_P$ and $V_S$ | Role of the reference frequency |
| --- | --- | --- | --- |
| `hysteretic` | Storage and loss moduli | Storage speeds | None, unless matching models |
| `kjartansson` | Material $Q$ | Phase speeds at the reference frequency | Fixes the phase speeds |
| `kelvin_voigt` | Elastic stiffness and viscosity | Storage speeds | Fixes the damping ratios |

Storage speed means the square root of the real part of the modulus divided by density. It differs slightly from phase speed in a lossy material. For P waves use the constrained modulus M. For S waves use the shear modulus G. All three models leave water lossless.

## What happens to 2% damping?

For each material, $D$ is half the ratio of the loss modulus to the storage modulus. The modulus quality factor is $Q=1/(2D)$. The table shows a material given 2% damping at 20 Hz.

| Model | 10 Hz | 20 Hz | 40 Hz |
| --- | ---: | ---: | ---: |
| Hysteretic | 2% | 2% | 2% |
| Kjartansson | 2% | 2% | 2% |
| Kelvin–Voigt | 1% | 2% | 4% |

The first two rows have the same loss ratio. The Kjartansson model also changes the storage modulus with frequency to satisfy causality. Hysteretic damping omits that change and may produce motion before an arrival in time records. Kelvin–Voigt is causal and gives increasing loss with frequency. Choose the model supported by the measured frequency dependence. An increase in attenuation per metre by itself does not establish that $D$ increases.

![Material model comparison for a matched homogeneous solid](verification/damping_models.png)

The figure shows a plane shear wave. [Reproduce the figure](verification/compare_material_laws.py) or inspect [its values](verification/damping_models.csv). The three models have identical complex moduli at 20 Hz. Layering and the receiver response can further change which surface mode is measured. Calculate the complex modal wavenumber to obtain the attenuation of a particular surface wave.

## Setting values

- Enter dimensionless `dp` and `ds` in Python and Synthetic Simulation. Use 0.02 for 2%.
- `DAMPING_MODE = "per_material"` reads individual rows. `"uniform"` assigns `UNIFORM_DAMPING` to P and S in every solid, including the half-space. `"elastic"` sets both to zero. These options control the values, while `DAMPING_MODEL` controls their frequency dependence.
- A single supplied ratio applies to both P and S. An explicit zero overrides scalar damping. Where both are missing, the Python solver argument `damping=` supplies both ratios under the selected law. Scalar and row inputs use identical equations.
- The input range is $0\leq D<0.5$. If any solid P or S ratio is zero, waveform integration follows an outgoing contour in complex wavenumber. This leaves the material properties unchanged. For Kelvin–Voigt, the reference ratio is subject to the input bound. The evaluated ratio at a higher frequency can exceed it. SRipple warns when a calculated P or S ratio reaches 0.5 because the loss modulus then equals or exceeds the storage modulus. Check the reference frequency, material ratios and requested band. The warning leaves the result unchanged. No clipping is applied.
- Specify a positive `reference_frequency_hz` for Kjartansson and Kelvin–Voigt. In the notebook use `REFERENCE_FREQUENCY_HZ`. This setting is independent of the source frequency and the mesh design frequency.
- When rerunning older inputs, change `frequency_independent` or `current` to `hysteretic`. Change the old `kramers_kronig` alias to `kjartansson`. Only the three names in the table are accepted. Earlier scalar-only calculations used a different complex speed convention. Recompute those results before comparing them with this version.

## Compare models at one frequency

```python
import sripple as sr

base = sr.SeabedProfile.from_arrays(
    [], [200.0], [400.0], [1800.0], dp=[0.02], ds=[0.02],
    damping_model="hysteretic",
)
for law in sr.DAMPING_MODELS:
    profile = base.convert_damping_model(law, 20.0)
    modes = sr.compute_modes(profile, [10.0, 20.0, 40.0])
    print(law, modes.attenuation[:, 0])
```

In Synthetic Simulation, set `DAMPING_MODEL` to the law used for the input values and `CONVERT_TO_MODEL` to the target law. Leave `CONVERT_TO_MODEL = None` to use the inputs directly. When converting, SRipple preserves both complex moduli at the chosen frequency. For example, it changes the input speed when going from a storage-speed model to a phase-speed model. Repeating a calculation with the same numeric speeds and simply switching the name can change the reference modulus.

## Hysteretic damping

At positive angular frequency $\omega$, SRipple uses the time factor $e^{-i\omega t}$. Let $C_0=\rho V^2$ denote the storage modulus for a P or S wave. The hysteretic model gives

$$
C^{\ast}(\omega)=C_0(1-2iD).
$$

The frequency-independent material law is useful for frequency-domain comparisons. It is noncausal when extended over the entire spectrum.

## Kelvin–Voigt viscous damping

The spring and dashpot in parallel have the same strain. Stress is the sum of the elastic stress and the stress proportional to strain rate. [Langdon, Elegbe and McAleavey (2015), Eq. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4503392/) give the shear form. SRipple uses the opposite Fourier sign and applies this law to the P and S moduli. For each modulus,

$$
\eta=\frac{2 D_{\mathrm{ref}} C_0}{2\pi f_{\mathrm{ref}}},\qquad
C^{\ast}(\omega)=C_0-i\omega\eta
=C_0\left(1-2iD_{\mathrm{ref}}\frac{f}{f_{\mathrm{ref}}}\right).
$$

Viscosity $\eta$ has units of Pa·s. Consider $V_S=200$ m/s, density $\rho=1800$ kg/m³ and $D_S=0.02$ at 20 Hz. The shear storage modulus is $G_0=72$ MPa and the shear viscosity is about 22,918 Pa·s. Report the reference frequency with the damping ratio. Doubling that frequency while keeping $D_S$ fixed halves the inferred viscosity. To change the reference frequency while preserving viscosity, use `convert_damping_model("kelvin_voigt", new_frequency)`.

## Kjartansson constant Q

[Kjartansson (1979), Eqs. 18 and 21–26](https://doi.org/10.1029/JB084iB09p04737) gives the constant-Q power law.

Both the frequency $f$ and the reference frequency $f_{\mathrm{ref}}$ are positive and expressed in Hz. The angular frequency is $\omega=2\pi f$. Density $\rho$ is in kg/m³. For either P or S, let $c_{\mathrm{ref}}$ be the input phase speed in m/s and $D$ be the dimensionless input damping ratio (`dp` or `ds`). Enter 0.02 for 2%. Define

$$
Q=\frac{1}{2D},\qquad \gamma=\frac{\tan^{-1}(2D)}{\pi}.
$$

At $D=0$, use $\gamma=0$ and the elastic limit $Q=\infty$. Here $Q$ is the **modulus storage-to-loss ratio**. The complex P-wave modulus $M_P^{\ast}=\lambda^{\ast}+2\mu^{\ast}$ and shear modulus $\mu^{\ast}$ are

$$
M_P^{\ast}(f)=\rho V_{P,\mathrm{ref}}^2\cos^2(\pi\gamma_P/2)
\left(\frac{f}{f_{\mathrm{ref}}}\right)^{2\gamma_P}e^{-i\pi\gamma_P},
$$

$$
\mu^{\ast}(f)=\rho V_{S,\mathrm{ref}}^2\cos^2(\pi\gamma_S/2)
\left(\frac{f}{f_{\mathrm{ref}}}\right)^{2\gamma_S}e^{-i\pi\gamma_S}.
$$

The **bulk modulus** is $K^{\ast}=M_P^{\ast}-(4/3)\mu^{\ast}$. The corresponding homogeneous P or S body wave has

$$
c(f)=c_{\mathrm{ref}}(f/f_{\mathrm{ref}})^\gamma,
\qquad
\alpha(f)=\frac{2\pi f}{c(f)}\tan(\pi\gamma/2),
$$

where $\alpha$ is in Np/m and a travelling amplitude decays as $e^{-\alpha r}$. For a layered surface wave, its phase speed and attenuation must still be solved from the full layered boundary-value problem. They are not obtained by inserting a material $V_S$ into this body-wave equation.

The cosine normalization ensures that $c(f_{\mathrm{ref}})=c_{\mathrm{ref}}$ even with finite damping. Hysteretic and Kelvin–Voigt damping treat $\rho V^2$ as the storage modulus. Keeping the same numerical speeds when switching to Kjartansson therefore introduces differences of order $D^2$ at the reference frequency.

### Causality and Kramers–Kronig relations

Loss and phase dispersion are linked by a causal power-law constitutive response, rather than adding attenuation to an otherwise fixed real wave speed. The negative-frequency response is the complex conjugate of the positive-frequency response. For the homogeneous compliance $J=1/M_P^{\ast}$, the real and imaginary parts obey

$$
\mathrm{Re} J(\omega)=\frac{2}{\pi}\mathrm{PV}
\int_0^\infty \frac{\Omega \mathrm{Im} J(\Omega)}{\Omega^2-\omega^2}\mathrm{d}\Omega.
$$

The tests evaluate this relation with an independent quadrature after pairing the two sides of the principal-value pole and mapping the infinite interval to $(0,1)$. They also check the published phase-speed and attenuation equations, Rayleigh and SH analytic solutions, frequency-dependent assembly, caches, mode shapes, waveforms and archive round trips.


The Kramers–Kronig relations express the link between loss and dispersion in causal response functions. Both Kjartansson and Kelvin–Voigt satisfy causality. They predict different frequency dependences.

## Low-frequency simulations

For a fixed viscosity, halving the frequency halves the material damping ratio. Weak loss produces narrow peaks in the wavenumber integral. SRipple uses finer spacing around these peaks and can integrate the smooth remainder separately to stay within the sample budget.

In the 31-receiver example, selecting Kelvin–Voigt at 20 Hz gives a minimum material ratio of 0.0075% at 0.5 Hz. The split integral used 1,618,328 samples. Repeating the calculation with a larger budget used 2,220,006 samples. The largest relative difference in complex vertical displacement across the array was 0.0019%. This checks numerical convergence for this example. It does not establish that a soil has constant viscosity.

If a different profile still reaches the sample limit, inspect the frequency, damping units and reference frequency first. Increasing `MAX_WAVENUMBER_SAMPLES` allows further refinement at additional computational cost.

## Physical checks

SRipple checks the storage and loss of the bulk modulus $K^{\ast}=M_P^{\ast}-4\mu^{\ast}/3$. Storage must be positive and dissipation nonnegative. For hysteretic or Kelvin–Voigt inputs, this requires $D_P\geq (4/3)(V_S/V_P)^2D_S$. The Kjartansson check uses resolved moduli at the evaluation frequency. A pair of ratios can be valid over one band and inadmissible over another.

Use `profile.at_frequency(f)` before inspecting a frequency-dependent material with `sripple.profile.complex_moduli`. The returned profile is a single-frequency equivalent. Keep the original profile for all multi-frequency calculations. Check accuracy where high loss, a new mode or closely spaced modes make a branch difficult to resolve. Causality of the constitutive law alone cannot eliminate finite-band or finite-record effects.
