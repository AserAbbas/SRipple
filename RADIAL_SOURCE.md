# Inline horizontal excitation in SRipple

In [Synthetic Simulation](examples/synthetic_simulation.ipynb), set `SOURCE_DIRECTION = "radial"` and enable the radial displacement row. Run the notebook from the beginning after a source change. Vertical excitation remains the default.

The positive force direction is $+x$ along the array. Receiver $x$ coordinates can lie on either side. A radial receiver measures displacement away from the source, so it uses opposite axes to the left and right. A vertical receiver measures motion in the depth direction. Positive pressure is compression. The synthetic solver preserves the polarity of each receiver. The unsigned-distance dispersion image first aligns the two sides and uses one channel per distinct distance. A transverse force is perpendicular to the array ($+y$).

## Python example

~~~python
import numpy as np
import sripple as sr

soil = sr.SeabedProfile.from_arrays(
    [6.], [150., 250.], [370., 500.], [1700., 1800.],
    dp=[.02, .02], ds=[.03, .02], water_depth=10.)
f = [6., 18., 28.]
m = sr.compute_modes_auto(soil, f, source_direction="radial")
speed, rank = m.predominant("ux")
records = sr.synthetic_sensor_records(
    soil, f, [-20., 20., 30.], source_direction="radial",
    components=("ux", "uz", "exx", "p"))
np.testing.assert_allclose(records["ux"][:, 0], -records["ux"][:, 1])
~~~

Remove `water_depth` and omit pressure for a dry surface. The signed offset is $\Delta x=x-x_s$ in metres, where $x$ and $x_s$ are the receiver and source coordinates. Zero horizontal offset is singular when the source and receiver coincide. At different depths, SRipple permits zero horizontal offset and uses the positive $x$ limit for radial motion. The outward radial component `ux` is $u_r$. To express it along a fixed $+x$ instrument axis, use $u_x=\mathrm{sgn}(\Delta x) u_r$. A finite strain gauge must stay entirely on one side of the source. Its [average strain](docs/SIMULATION_NOTES.md#convergence-and-finite-gauges) is the displacement difference across the gauge divided by its length.

## Modal calculation

[Lellouch, Shimony and Sinitsyn (2024), Eq. 1](https://doi.org/10.1029/2023GL105885) give the source and receiver factors for Rayleigh waves. For the same mode, a vertical force and vertical receiver contribute two vertical factors. Replacing one or both with an inline component replaces the corresponding factor with the horizontal surface eigenfunction.

SRipple applies this idea to the [coupled displacement–pressure eigenproblem](METHODS.md#fluid-solid-coupling). For each simple pole, the source projection in the coefficient is the magnitude of the vertical left eigenvector entry for a vertical force. For inline excitation it is the horizontal left eigenvector magnitude divided by the magnitude $\lvert k\rvert$ because the horizontal equation is scaled by $k$. The receiver factors and the normalization stay the same. Source direction affects the ranking. It leaves every mode’s propagation speed and attenuation unchanged. The ranking describes the P–SV modal coefficients before geometric spreading, attenuation over the travel distance, or interference. It excludes the SH projection and body-wave continuum included in the synthetic calculation.

## Finite-distance calculation

For a unit force in the $+x$ direction, the solver evaluates the longitudinal column of the coupled P–SV compliance and the SH compliance. Let $\xi=kr$, where $k$ is horizontal wavenumber and $r$ is positive distance from the source. Averaging over propagation azimuth gives the following weights for integration with measure $k\mathrm{d}k/(2\pi)$.

| Output | Longitudinal P–SV weight | SH weight |
|---|---|---|
| Inline displacement | $J_0(\xi)-J_1(\xi)/\xi$ | $J_1(\xi)/\xi$ |
| Vertical displacement | $iJ_1(\xi)$ times the cross compliance | $0$ |
| Water pressure | Same as vertical, times water stiffness | $0$ |

For strain, differentiate both displacement weights with respect to $r$. These projections follow from integrating the squared cosine and squared sine of the azimuth for horizontal motion and a single cosine for the cross term. See [NIST DLMF §10.9](https://dlmf.nist.gov/10.9) and [§10.6](https://dlmf.nist.gov/10.6). The radial motion includes an SH contribution even though the array is inline. Swapping the transverse and inline receiver labels alone would give incorrect near-field amplitudes.

The numerical integration removes and restores the homogeneous SH response, static terms and leading large-wavenumber corrections. The solver checks spacing and range convergence separately. In the hydrophone response the pressure is evaluated immediately above the solid surface. The model assumes horizontal isotropic solid layers, optional inviscid water, nonzero source distance and elastic or damped solids. See [depth calculations](DEPTH.md) for buried geometry.

## Attribution and checks

**Rayleigh waves on land** · Cite [Bhaumik and Cox (2026), Eqs. 7–8](https://arxiv.org/abs/2611.19591) for selecting the predominant Rayleigh mode from vertical surface motion under a vertical force.

**Scholte waves under water** · Cite [**Abbas (2026), SRipple v0.6.1**](https://doi.org/10.5281/zenodo.25410572), for the coupled water–solid calculation and the choice of predominant mode for each sensor. This applies to both vertical and inline forces.

**Other sensors and forces** · Cite SRipple for the extensions to radial motion, strain, pressure and inline excitation. [Lellouch et al. (2024), Eq. 1](https://doi.org/10.1029/2023GL105885) describe directional factors for Rayleigh waves on land.

The complete distribution includes `tests/test_radial.py`. It checks the dry and water-loaded half-space against the scalar Lamb solution, evaluates layered modal residues by state-space integration, and checks polarity, reciprocity, pressure, strain, gauge averaging, cache separation and archive reloads. These are numerical checks for the specified geometries. They do not establish the accuracy of an arbitrary field acquisition.
