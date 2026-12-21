# SRipple changes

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
