# <picture><source media="(prefers-color-scheme: dark)" srcset="brand/sripple-icon-dark.svg"><img src="brand/sripple-icon.svg" alt="SRipple" width="36" align="absmiddle"></picture> Synthetic Simulation

[Open the notebook](../examples/synthetic_simulation.ipynb) · [Preview the results](Preview.html) · [Installation](../README.md#run-the-example)

With the notebook dependencies available, open the example in the extracted archive. If SRipple is absent from the kernel, the example loads the adjacent project’s `src/sripple` package. To run a copy of the notebook on its own, install the GitHub preview with `python -m pip install ".[notebook]"` from the extracted project folder first. PyPI 0.5.0 provides the earlier notebook. Start with **Restart Kernel and Run All Cells**. Review the profile, geometry and source before interpreting the traces and dispersion image.

[Input and output controls](NOTEBOOK_FUNCTIONS.md) · [Simulation notes](SIMULATION_NOTES.md) · [Export waveforms](../WAVEFORM_EXPORT.md)

## Define the ground in Step 1

Edit `LAYERS` from the surface downward. The example has 6 m of soil over a slower 8 m layer. Enter the underlying material in `HALFSPACE` without a thickness. For a uniform half-space, set `LAYERS = []`.

Set `WATER_DEPTH_M` to the depth of water above the soil in metres. To simulate the same solids on land, use `WATER_DEPTH_M = None` and leave the pressure receivers off. Run the profile cell again and check the plotted layer boundaries and velocities.

The saved `notebook_settings.json` records the inputs you executed. The file `simulation_settings.json` describes the model used by the solver, including any damping conversion.

## Citation

If you use SRipple in your research, teaching, or professional consulting, please cite the version you used.

> Abbas, Aser (2026). *SRipple* (Version 0.5.1) [Computer software]. GitHub preview. Zenodo (all versions). [https://doi.org/10.5281/zenodo.25410572](https://doi.org/10.5281/zenodo.25410572)

Please also cite the [methods you use](../METHODS.md). [Citation file](../CITATION.cff) · [BibTeX](../CITATION.bib) · [GNU GPL version 3 or later](../LICENSE.txt)
