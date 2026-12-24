# SRipple changes

## 0.6.2

- Prevent a rounding error at the end of a solid layer or water column from creating an extra element. Affected models could return incorrect phase velocities, attenuation and modal coefficients without a warning. The error could also prevent wavefield decomposition. Recheck earlier layered modal calculations if you did not verify the modes independently. The direct waveform integration is unchanged.
- Update the brief acknowledgement at the end of the opening cell in both notebooks.

## 0.6.1

- Check the actual resolution of finite layers and water during adaptive modal calculations. Very coarse inputs that exhausted the refinement budget now report unverified results. Recheck earlier modal calculations that used a coarse user-defined mesh.
- Follow tracked branches in the optional dispersion overlay. Preserve mode identities when sorting, plotting and comparing with continuum roots. Reject mismatched reference seeds or damping. Report an unresolved pick for tied maxima at different velocities.
- Stabilize the decomposition of thin layers at long wavelengths. Check additional poles on both the wavelength and layer-thickness scales. Keep the original reconstruction and quadrature tolerances.
- Verify the reduced modal calculation against the original eigenproblem and fall back to a dense solve when necessary. Check critical wavenumbers and Love-wave cutoffs. Preserve missing modes in plots.
- Keep the executed source and acquisition settings with the records. Check current native files for inconsistent metadata, dimensions, sample types and changed samples. Reject incomplete damped modal archives. Preserve resolved Kelvin–Voigt loss ratios on reload and require a Boolean overwrite flag.
- Account for exact upper Fourier bins, full-scale signed integer sources, edited cache entries, repeated frequencies and mixed receiver groups. Require ObsPy 1.5.2 or newer for the tested waveform export environment.

## 0.6.0

- Simulate sources and receivers below the ground or seabed and in water. Save the depths with the waveforms. See [Depth conventions](DEPTH.md).
- Launch the new Wavefield Decomposition notebook with `sripple notebook decomposition`. Separate contributions to vertical surface or seabed displacement and inspect the reconstruction checks.
- Improve surface and buried waveform integration for elastic and partly damped materials, thin layers at long wavelengths and small offsets. Earlier versions could report convergence for inaccurate thin-layer responses. Recalculate results in that regime.
- Check derived measurements even when a callback reuses memory. Reject incomplete depth metadata and invalid tolerances.
- Add a thin-layer reference calculation and extend the checks for dispersion, material damping, buried waveforms and wavefield decomposition.
- Normalize material numbers before evaluating moduli. If you built profiles directly from narrow NumPy integers or single-precision values, recalculate earlier results. Overflow could alter the model even when integration converged.
- Preserve decomposition coordinates when input arrays are reused. Handle identical basal layers and matched shear properties with different P speeds.
- Check signed wavenumbers at elastic thresholds and reject a zero of the vertical response in the pole search. Identify which quantities controlled convergence.
- Validate numeric controls before reusing cached responses. Preserve depth metadata during export and display single-receiver and cropped records.

## Earlier releases

The 0.5 series includes the Synthetic Simulation notebook. The 0.5.2 installation includes JupyterLab and scientific dependencies by default. See the [release history](https://github.com/AserAbbas/SRipple/releases) for earlier versions.
