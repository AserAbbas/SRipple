# SRipple 0.5.0

Simulate seismic records for a point force acting on layered ground, with or without an overlying water layer. The [Synthetic Simulation notebook](examples/synthetic_simulation.ipynb) shows how the source, soil and receiver positions affect the motion recorded across an array.

[Preview the example](examples/Preview.html) · [Methods and references](METHODS.md) · [License and citation](#license-and-citation)

## Example soil profiles

[Four example profiles](examples/README.md#example-soil-profiles) are available in Step 1. Use `dry_halfspace` to study uniform soil or `dry_layer` for a softer layer over a stiffer half-space. Compare `water_reversal` with `dry_reversal` to study how water changes the response for the same solids. Keep `PROFILE_NAME = "custom"` to enter your own soil properties. The initial values reproduce the submerged example.

## Run the example

Extract the source archive. Open a terminal in the folder containing `pyproject.toml`. In a fresh Python environment, run

```sh
python -m pip install ".[notebook]"
python -m jupyterlab
```

Open `examples/synthetic_simulation.ipynb`. Keep the four helper files beside it. Choose **Restart Kernel and Run All Cells**. The first run uses Kjartansson constant Q with speeds specified at 20 Hz.

1. Check the soil profile, receiver geometry and source spectrum in Steps 1–3.
2. Run the calculation in Step 4. Read any integration warnings before interpreting amplitudes.
3. Compare receiver records in Step 5 and inspect the dispersion image in Step 6.
4. Save the results in Step 7. For a spreadsheet, set `WAVEFORM_FORMATS = ["csv"]`. The [export guide](WAVEFORM_EXPORT.md) also covers DAT, miniSEED and SU.

After a wheel installation, copy the entire `share/sripple` directory from the active Python environment to a writable folder before opening the notebook. To locate it, run

```sh
python -c "import sys; from pathlib import Path; print(Path(sys.prefix) / 'share' / 'sripple')"
```

## Choose the physical model

See [material damping](DAMPING_MODELS.md), [radial forces](RADIAL_SOURCE.md) and [transverse motion](examples/LOVE_AND_TRANSVERSE.md). The synthetic calculation includes body waves and surface waves. The optional theoretical modal calculation helps interpret the dispersion image.

## Check the installation

For a source installation, run `python -m pip install ".[test,waveforms]"` and `python -m pytest tests`. For a wheel installation with the notebook dependencies, run `python verification/check_notebooks.py check-output` from the copied folder. Use a new output directory each time. The check runs the notebook and compares its traces, spectra, frequencies and dispersion picks with the supplied reference.

## License and citation

Aser Abbas is the author of SRipple. You may use SRipple for any purpose, including commercial work.

SRipple is free software. You can redistribute it and/or modify it under the terms of the [GNU General Public License](LICENSE.txt) as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version (`GPL-3.0-or-later`).

SRipple is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY, without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the [GNU General Public License](LICENSE.txt) for details.

If you share the software, preserve the applicable notices and follow the GPL requirements for providing corresponding source code. See [Methods and software credits](METHODS.md) for the external sources used in developing SRipple.

### Citation

If you use SRipple in your research, teaching, or professional consulting, please cite the version you used.

> Abbas, Aser (2026). *SRipple* (Version 0.5.0) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25410573](https://doi.org/10.5281/zenodo.25410573)

[CITATION.cff](CITATION.cff) · [BibTeX](CITATION.bib). 

**Optional Rayleigh mode selection on land** · Cite [Bhaumik and Cox (2026), Eqs. 7–8](https://arxiv.org/abs/2611.19591) for selecting the predominant Rayleigh mode from vertical surface motion under a vertical force.

**Scholte waves under water** · Cite **Abbas (2026), SRipple v0.5.0**, for the coupled water–solid calculation and the choice of predominant mode for each sensor. This applies to both vertical and inline forces.

**Other sensors and forces** · Cite SRipple for the extensions to radial motion, strain, pressure and inline excitation. [Lellouch et al. (2024), Eq. 1](https://doi.org/10.1029/2023GL105885) describe directional factors for Rayleigh waves on land.

Please also cite the technical references for the methods you use. The first cell of the notebook lists them.
