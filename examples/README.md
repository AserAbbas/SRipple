# Synthetic Simulation

[Open the notebook](synthetic_simulation.ipynb) · [Preview the results](Preview.html) · [Installation](../README.md#run-the-example)

Keep the Python helpers in this directory alongside the notebook. Start with **Restart Kernel and Run All Cells**. Review the profile, geometry and source before interpreting the traces and dispersion image.

[Input and output controls](NOTEBOOK_FUNCTIONS.md) · [Simulation notes](SIMULATION_NOTES.md) · [Export waveforms](../WAVEFORM_EXPORT.md)

## Example soil profiles

Select a name with `PROFILE_NAME` in Step 1. These synthetic examples illustrate specific changes in layering or water depth. The layer order runs downward. The last material extends to infinite depth. Damping inputs are fractions.

| Profile | Water (m) | Solid thickness (m) | Vs (m/s) | Vp (m/s) | Density (kg/m³) | dp | ds |
|---|---|---|---|---|---|---|---|
| `water_reversal` | 10 | 6, 8, ∞ | 250, 130, 350 | 1600, 1520, 1750 | 1900, 1700, 1950 | 0.005, 0.006, 0.003 | 0.03, 0.04, 0.015 |
| `dry_reversal` | None | 6, 8, ∞ | 250, 130, 350 | 1600, 1520, 1750 | 1900, 1700, 1950 | 0.005, 0.006, 0.003 | 0.03, 0.04, 0.015 |
| `dry_halfspace` | None | ∞ | 200 | 400 | 1800 | 0.02 | 0.02 |
| `dry_layer` | None | 10, ∞ | 200, 400 | 400, 800 | 1800, 2000 | 0.02, 0.02 | 0.02, 0.02 |

The examples use the damping law and reference frequency in Step 1. The default interprets the velocities as Kjartansson phase speeds at 20 Hz. Choose `per_material` to use the table values. Choose `uniform` to replace both damping ratios in every solid. The default water properties are 1500 m/s and 1000 kg/m³.

To edit a named model, set `PROFILE_NAME = "custom"` and enter its rows in `LAYERS`, `HALFSPACE` and `WATER_DEPTH_M`. Check the profile figure before continuing. The saved `notebook_settings.json` records the profile name and the selected input rows. The exported `simulation_settings.json` contains the model used by the solver.

## Citation

If you use SRipple in your research, teaching, or professional consulting, please cite the version you used.

> Abbas, Aser (2026). *SRipple* (Version 0.5.0) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25410573](https://doi.org/10.5281/zenodo.25410573)

Please also cite the [methods you use](../METHODS.md). [Citation file](../CITATION.cff) · [BibTeX](../CITATION.bib) · [GNU GPL version 3 or later](../LICENSE.txt)
