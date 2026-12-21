<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/sripple-dark.svg">
  <img src="docs/brand/sripple.svg" alt="SRipple" width="320">
</picture>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25410572.svg)](https://doi.org/10.5281/zenodo.25410572)
[![PyPI](https://img.shields.io/pypi/v/sripple.svg)](https://pypi.org/project/sripple/)
[![Python requirement](https://img.shields.io/badge/Python-%3E%3D3.9-blue.svg)](https://pypi.org/project/sripple/)
[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](https://github.com/AserAbbas/SRipple/blob/main/LICENSE.txt)

[![SRipple distribution](https://github.com/AserAbbas/SRipple/actions/workflows/publish.yml/badge.svg)](https://github.com/AserAbbas/SRipple/actions/workflows/publish.yml)
[![Tests](https://github.com/AserAbbas/SRipple/actions/workflows/tests.yml/badge.svg)](https://github.com/AserAbbas/SRipple/actions/workflows/tests.yml)
[![Code quality](https://github.com/AserAbbas/SRipple/actions/workflows/quality.yml/badge.svg)](https://github.com/AserAbbas/SRipple/actions/workflows/quality.yml)
[![Documentation](https://github.com/AserAbbas/SRipple/actions/workflows/docs.yml/badge.svg)](https://github.com/AserAbbas/SRipple/actions/workflows/docs.yml)
[![Codacy code quality](https://app.codacy.com/project/badge/Grade/d22f445cd6d4461d8562774ef2eb9957?branch=main)](https://app.codacy.com/gh/AserAbbas/SRipple/dashboard)
[![Codecov](https://codecov.io/gh/AserAbbas/SRipple/branch/main/graph/badge.svg)](https://app.codecov.io/gh/AserAbbas/SRipple)

**Version 0.5.2** · [Download the complete ZIP](https://github.com/AserAbbas/SRipple/archive/refs/tags/v0.5.2.zip)

Simulate seismic records for a point force acting on layered ground, with or without an overlying water layer. The [Synthetic Simulation notebook](examples/synthetic_simulation.ipynb) shows how the source, soil and receiver positions affect the motion recorded across an array.

[User guide](https://www.aserabbas.com/software/sripple/) · [Waveform comparisons](verification/WAVEFORMS.md) · [Example settings](docs/NOTEBOOK_FUNCTIONS.md) · [Methods and references](METHODS.md) · [License and citation](#license-and-citation)

In Step 1, edit the layers, half-space and water depth directly. Set `WATER_DEPTH_M = None` for land or `LAYERS = []` for a uniform half-space. [Model setup and controls](docs/README.md)

## Run the example

Open a terminal in the folder where you want to work. Run these commands in the same Python environment.

```sh
pip install sripple
sripple notebook
```

The first command installs SRipple, JupyterLab and the dependencies for plotting, theoretical modes and waveform export. The second saves a fresh copy of `synthetic_simulation.ipynb` in your folder and opens it in JupyterLab. If the name is taken, SRipple adds a number to the new copy. To resume your work, reopen the file you edited.

**Upgrading from an earlier version?** Run `pip install --upgrade sripple` first. Your saved notebooks keep their original settings and code. Run `sripple notebook` to get the matching example.

To save a copy without launching JupyterLab, run `sripple notebook --copy-only`. To choose an existing folder, use `sripple notebook --directory "My project"`. If the command is unavailable, use `python -m pip install --upgrade sripple` and `python -m sripple notebook` with the same Python interpreter.

Choose **Restart Kernel and Run All Cells**. The first run uses Kjartansson constant-Q damping with speeds specified at 20 Hz.

1. Check the soil profile, receiver geometry and source spectrum in Steps 1–3.
2. Run the calculation in Step 4. Read any integration warnings before interpreting amplitudes.
3. Compare receiver records in Step 5 and inspect the dispersion image in Step 6.
4. Save the results in Step 7. For a spreadsheet, set `WAVEFORM_FORMATS = ["csv"]`. The [export guide](WAVEFORM_EXPORT.md) also covers DAT, miniSEED and SU.

Step 6 uses cylindrical steering by default. Set `IMAGE_STEERING = "plane"` to reproduce the earlier image. Choose `IMAGE_WEIGHTING = "sqrt"` to multiply each receiver by the square root of its horizontal distance from the source. The default `"none"` gives equal weights.

### Using the ZIP

Extract the complete archive. Open a terminal in the folder containing `pyproject.toml` and run `python -m pip install .` followed by `sripple notebook`. You can also open `examples/synthetic_simulation.ipynb` directly. Keep `examples` and `src` together if you use the source copy with the dependencies already installed.

If JupyterLab reports a version mismatch, select the kernel where you installed SRipple 0.5.2, restart it and run all cells. Verify the selected environment with `python -m sripple --version`.

## Choose the physical model

See [material damping](DAMPING_MODELS.md), [radial forces](RADIAL_SOURCE.md) and [transverse motion](docs/LOVE_AND_TRANSVERSE.md). The synthetic calculation includes body waves and surface waves. The optional theoretical modal calculation helps interpret the dispersion image.

## Check the installation

### Run the optional notebook check

Activate the Python environment where you installed SRipple. The check runs a fresh copy of the installed example and compares the waveforms, frequencies, spectra and dispersion picks with the supplied reference. Your edited notebook stays unchanged.

Choose **one** of the commands below. Run it in a writable folder. Each run needs a new output folder, so change `check-output` if that name already exists.

**If you extracted the source archive**, open the folder containing `pyproject.toml` and run

```sh
python verification/check_notebooks.py check-output
```

**If you copied only the notebook**, use the checker installed with SRipple. You can run it from the folder containing your notebook.

In Windows PowerShell, run

```powershell
$check = python -c "from pathlib import Path; import sys; print(Path(sys.prefix) / 'share/sripple/verification/check_notebooks.py')"
python "$check" check-output
```

In Bash or Zsh, run

```sh
check=$(python -c "from pathlib import Path; import sys; print(Path(sys.prefix) / 'share/sripple/verification/check_notebooks.py')")
python "$check" check-output
```

A successful run prints `Synthetic Simulation checks passed.` The output folder contains the executed notebook and `report.json` with the numerical differences.

### Run the full test suite

[GitHub Actions](https://github.com/AserAbbas/SRipple/actions/workflows/tests.yml) runs the numerical tests on Linux with Python 3.9, 3.12 and 3.13, and on Windows with Python 3.12. The Linux 3.12 run measures line coverage. The [quality check](https://github.com/AserAbbas/SRipple/actions/workflows/quality.yml) checks for syntax errors, invalid comparisons and undefined names. Its summary lists unused imports and variables separately.

From the extracted source folder containing `pyproject.toml`, run

```sh
python -m pip install ".[test]"
python -m pytest tests
```

## License and citation

Aser Abbas is the author of SRipple. You may use SRipple for any purpose, including commercial work.

SRipple is free software. You can redistribute it and/or modify it under the terms of the [GNU General Public License](LICENSE.txt) as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version (`GPL-3.0-or-later`).

SRipple is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY, without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the [GNU General Public License](LICENSE.txt) for details.

If you share the software, preserve the applicable notices and follow the GPL requirements for providing corresponding source code. See [Methods and software credits](METHODS.md) for the external sources used in developing SRipple.

### Citation

If you use SRipple in your research, teaching, or professional consulting, please cite the version you used.

> Abbas, Aser (2026). *SRipple* (Version 0.5.2) [Computer software]. Zenodo (all versions). [https://doi.org/10.5281/zenodo.25410572](https://doi.org/10.5281/zenodo.25410572)

[CITATION.cff](CITATION.cff) · [BibTeX](CITATION.bib). 

**Synthetic waveforms** · Cite [Kennett and Kerry (1979)](https://doi.org/10.1111/j.1365-246X.1979.tb06779.x) for the layered response and [Kennett (1980)](https://doi.org/10.1111/j.1365-246X.1980.tb04299.x) for wavenumber integration. SRipple computes the surface impedance recursively using reflected waves. [Jiang et al. (2025), Eqs. 5 and 7](https://doi.org/10.1186/s40623-025-02164-2) describe the impedance relations.

**Optional theoretical modes** · Cite [Bhaumik and Cox (2026)](https://arxiv.org/abs/2611.19591) for the thin-layer Rayleigh calculation on land. Their Eqs. 7–8 apply to predominant-mode selection for vertical motion under a vertical force. Cite Abbas (2026), SRipple, for the coupled Scholte calculation and sensor-specific extensions.

See the [citation guide](METHODS.md) for damping, fluid–solid coupling, dispersion imaging and wavefield decomposition.
