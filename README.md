# SRipple 0.5.0

Simulate seismic records for a point force acting on layered ground, with or without an overlying water layer. The [Synthetic Simulation notebook](examples/synthetic_simulation.ipynb) shows how the source, soil and receiver positions affect the motion recorded across an array.

[Preview the example](docs/Preview.html) · [Methods and references](METHODS.md) · [License and citation](#license-and-citation)

In Step 1, edit the layers, half-space and water depth directly. Set `WATER_DEPTH_M = None` for land or `LAYERS = []` for a uniform half-space. [Model setup and controls](docs/README.md)

## Run the example

Extract the source archive. Open a terminal in the folder containing `pyproject.toml`. In a fresh Python environment, run

```sh
python -m pip install ".[notebook]"
python -m jupyterlab
```

Open `examples/synthetic_simulation.ipynb`. You can also copy this notebook alone to any writable folder. The installed package provides the supporting code. Choose **Restart Kernel and Run All Cells**. The first run uses Kjartansson constant Q with speeds specified at 20 Hz.

1. Check the soil profile, receiver geometry and source spectrum in Steps 1–3.
2. Run the calculation in Step 4. Read any integration warnings before interpreting amplitudes.
3. Compare receiver records in Step 5 and inspect the dispersion image in Step 6.
4. Save the results in Step 7. For a spreadsheet, set `WAVEFORM_FORMATS = ["csv"]`. The [export guide](WAVEFORM_EXPORT.md) also covers DAT, miniSEED and SU.

If you installed the wheel with the notebook dependencies, run this command in a writable folder to copy the notebook from your Python environment. Choose a folder without an existing copy.

```sh
python -c "import sys, pathlib; p = pathlib.Path('synthetic_simulation.ipynb'); data = (pathlib.Path(sys.prefix) / 'share' / 'sripple' / 'examples' / p).read_bytes(); p.open('xb').write(data)"
```

## Choose the physical model

See [material damping](DAMPING_MODELS.md), [radial forces](RADIAL_SOURCE.md) and [transverse motion](docs/LOVE_AND_TRANSVERSE.md). The synthetic calculation includes body waves and surface waves. The optional theoretical modal calculation helps interpret the dispersion image.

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
