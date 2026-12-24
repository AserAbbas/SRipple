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

**SRipple 0.6.2** · [User guide](https://www.aserabbas.com/software/sripple/) · [EDT and SPECFEM2D](verification/WAVEFORMS.md) · [Buried waveform checks](verification/DEPTH_CHECKS.md) · [Methods and references](METHODS.md)

SRipple simulates seismic waveforms on land and offshore. Two interactive notebooks let you model what a sensor records and explore which waves contribute to the motion.

## Run the example

**1. Install SRipple.** You need Python 3.9 or later. Open a terminal or Anaconda Prompt in your project folder and run

```sh
python -m pip install sripple
```

**2. Open a notebook.** Start with **Synthetic Simulation** to generate waveforms for an example soil profile. In the same terminal, run

```sh
sripple notebook
```

For **Wavefield Decomposition**, use the following command instead. This notebook shows how surface waves and body waves combine at the ground surface or seabed.

```sh
sripple notebook decomposition
```

**3. Run the example.** The notebook opens in JupyterLab in your browser. Select **Run → Run All Cells** to see the example plots. Then change the soil layers or water depth and run all cells again.

SRipple saves a new notebook in your project folder each time you launch an example. To continue working later, reopen your saved notebook in JupyterLab.

[Preview Synthetic Simulation](https://www.aserabbas.com/software/sripple/docs/Preview.html) · [Preview Wavefield Decomposition](https://www.aserabbas.com/software/sripple/docs/Decomposition-preview.html)

## Explore the examples

### Elastic waveforms

In **Synthetic Simulation**, set `DAMPING_MODE = "elastic"` and rerun from Step 1. This sets P and S damping to zero throughout the solids. Waves still spread, reflect and interfere. Check for late arrivals by repeating the run with a longer record.

In Python, use `profile.elastic()` together with `damping=0` to remove all loss. By itself, `damping=0` only fills missing values. Explicit material ratios take priority.

### Wavefield Decomposition

Both notebooks use `LAYERS`, `HALFSPACE` and damping fractions (`0.0125` for 1.25%). The examples start with different profiles and damping laws. To compare the same experiment, copy the full Step 1 settings and use the same vertical source and receiver positions at the surface or seabed. Compare the same frequency and account for the force spectrum. Decomposition uses a vertical force and vertical displacement receivers on the ground or seabed. It evaluates selected frequencies per unit force. In Step 1 use `WATER_DEPTH_M = None` for land or `WATER_DEPTH_M = 10.0` for 10 m of water. With water, the display switches from Rayleigh to Scholte modes. The column has a free top and constant sound speed and density. In Step 4, select any calculated frequency and receiver offset. The two plots show amplitude along the array and across frequencies. Set `SHOW_DETAILS = True` to see what happens when each term is removed and how it contributes to the total motion. Change the selection without rerunning the solver. Step 5 can save figures, the settings and a CSV with complex values and acceptance flags.

A successful reconstruction means that the complex terms add up to the independently integrated response within tolerance. It does not show that a single wave type dominates a field measurement. The notebook keeps the same integration path when you combine P and SV. The Python option `contour="elastic"` uses a different path for lossless models and returns a combined term.

### Synthetic Simulation

In Step 2 set `SOURCE_DEPTH_M` and each receiver group's `depth_m`. Zero is the ground or seabed, positive values are below it, and negative values are in the water. Use pressure for suspended receivers. The volume source is available from the Python API. Keep theoretical mode overlays off for depth runs. See [depth examples](DEPTH.md).

[Simulation notebook](examples/synthetic_simulation.ipynb) · [Decomposition notebook](examples/wavefield_decomposition.ipynb) · [Decomposition guide](docs/DECOMPOSITION.md) · [Methods](METHODS.md)

1. Check the soil profile, receiver geometry and source spectrum in Steps 1–3.
2. Run the calculation in Step 4. Read any integration warnings before interpreting amplitudes.
3. Compare receiver records in Step 5 and inspect the dispersion image in Step 6.
4. Save the results in Step 7. For a spreadsheet, set `WAVEFORM_FORMATS = ["csv"]`. The [export guide](WAVEFORM_EXPORT.md) also covers DAT, miniSEED and SU.

Step 6 uses cylindrical steering by default. Set `IMAGE_STEERING = "plane"` to reproduce the earlier image. Choose `IMAGE_WEIGHTING = "sqrt"` to multiply each receiver by the square root of its horizontal distance from the source. The default `"none"` gives equal weights.

## Choose the physical model

See [material damping](DAMPING_MODELS.md), [radial forces](RADIAL_SOURCE.md) and [transverse motion](docs/LOVE_AND_TRANSVERSE.md). The synthetic calculation includes body waves and surface waves. The optional theoretical modal calculation helps interpret the dispersion image.

## Automatic solver for theoretical modes

The default `damped_solver="auto"` in `compute_modes` checks each damped frequency separately. SRipple uses the faster reduced calculation when the matrices and modes pass numerical checks. Closely spaced modes can require dense QZ even at low damping. Well-separated modes can use the reduced result above 5%. Rejected trials are repeated with dense QZ. Elastic calculations use the dense solver.

Use `damped_solver="dense"` for reference calculations. Explicit `"reduced"` and `"sparse"` are still available. With `compute_modes_auto`, the final combined mesh check always uses dense QZ. See [Methods](METHODS.md#optional-reduction-of-the-modal-eigenproblem) for the diagnostics. Waveform synthesis, decomposition seeds and the Love-wave solver remain unchanged.

## Waveform verification

For the 0.6.0 benchmarks, see the [buried vertical-force comparison](verification/DEPTH_CHECKS.md) and the [thin-layer benchmark](verification/thin_layer_reference.py). The buried comparison checks vertical displacement with Kelvin–Voigt damping on land and under water.

[Compare SRipple 0.6.0 with EDT and SPECFEM2D](verification/WAVEFORMS.md). The five examples use matching material damping on land and zero material damping at the seabed.

## Help opening a notebook

- **Terminal cannot find `sripple`**. Run `python -m sripple notebook` or `python -m sripple notebook decomposition`.
- **JupyterLab shows a file list**. Open the notebook named in the terminal.
- **Notebook cannot import SRipple**. Select the Python environment where you installed SRipple under **Kernel → Change Kernel**, then run all cells again.

To check your installation, run `python -m sripple --version`. For this release it prints **SRipple 0.6.2**.

For additional launch options, run `sripple notebook --help`.

## Optional checks for developers

### Run the optional notebook check

Activate the Python environment where you installed SRipple. The check runs both installed notebooks outside the source tree. It compares the simulated traces, spectra and picks, then the complex Rayleigh, P and SV contributions, direct response and acceptance flags against saved references. It tests CSV and figure export on a temporary copy. Your edited notebooks stay unchanged.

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

A successful run prints `Both installed notebook checks passed.` The output folder contains the executed notebooks and `report.json` with the numerical differences.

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

> Abbas, Aser (2026). *SRipple* (Version 0.6.2) [Computer software]. Zenodo (all versions). [https://doi.org/10.5281/zenodo.25410572](https://doi.org/10.5281/zenodo.25410572)

[CITATION.cff](CITATION.cff) · [BibTeX](CITATION.bib). 

**Synthetic waveforms** · Cite [Kennett and Kerry (1979)](https://doi.org/10.1111/j.1365-246X.1979.tb06779.x) for the layered response and [Kennett (1980)](https://doi.org/10.1111/j.1365-246X.1980.tb04299.x) for wavenumber integration. SRipple computes the surface impedance recursively using reflected waves. [Jiang et al. (2025), Eqs. 5 and 7](https://doi.org/10.1186/s40623-025-02164-2) describe the impedance relations.

**Optional theoretical modes** · Cite [Bhaumik and Cox (2026)](https://arxiv.org/abs/2611.19591) for the thin-layer Rayleigh calculation on land. Their Eqs. 7–8 apply to predominant-mode selection for vertical motion under a vertical force. Cite Abbas (2026), SRipple, for the coupled Scholte calculation and sensor-specific extensions.

See the [citation guide](METHODS.md) for damping, fluid–solid coupling, dispersion imaging and wavefield decomposition.
