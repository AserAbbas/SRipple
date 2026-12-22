# SRipple

**SRipple 0.6.1**

SRipple simulates seismic waveforms on land and offshore. Two interactive notebooks let you model what a sensor records and explore which waves contribute to the motion.

## Install and run the notebook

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

## Explore the examples

### Elastic waveforms

In **Synthetic Simulation**, set `DAMPING_MODE = "elastic"` and rerun from Step 1. This sets P and S damping to zero throughout the solids. Waves still spread, reflect and interfere. Check for late arrivals by repeating the run with a longer record.

In Python, use `profile.elastic()` together with `damping=0` to remove all loss. By itself, `damping=0` only fills missing values. Explicit material ratios take priority.

### Wavefield Decomposition

Both notebooks use `LAYERS`, `HALFSPACE` and damping fractions (`0.0125` for 1.25%). The examples start with different profiles and damping laws. To compare the same experiment, copy the full Step 1 settings and use the same vertical source and receiver positions at the surface or seabed. Compare the same frequency and account for the force spectrum. Decomposition uses a vertical force and vertical displacement receivers on the ground or seabed. It evaluates selected frequencies per unit force. In Step 1 use `WATER_DEPTH_M = None` for land or `WATER_DEPTH_M = 10.0` for 10 m of water. With water, the display switches from Rayleigh to Scholte modes. The column has a free top and constant sound speed and density. In Step 4, select any calculated frequency and receiver offset. The two plots show amplitude along the array and across frequencies. Set `SHOW_DETAILS = True` to see what happens when each term is removed and how it contributes to the total motion. Change the selection without rerunning the solver. Step 5 can save figures, the settings and a CSV with complex values and acceptance flags.

A successful reconstruction means that the complex terms add up to the independently integrated response within tolerance. It does not show that a single wave type dominates a field measurement. The notebook keeps the same integration path when you combine P and SV. The Python option `contour="elastic"` uses a different path for lossless models and returns a combined term.

### Synthetic Simulation

In Step 2 set `SOURCE_DEPTH_M` and each receiver group's `depth_m`. Zero is the ground or seabed, positive values are below it, and negative values are in the water. Use pressure for suspended receivers. The volume source is available from the Python API. Keep theoretical mode overlays off for depth runs. See the depth examples in `DEPTH.md` in the source folder.

Theoretical P–SV modes use automatic solver selection based on matrix conditioning, modal coupling and the spacing between modes. The waveform calculation stays unchanged.

## Methods and examples

[Compare SRipple with EDT and SPECFEM2D](https://github.com/AserAbbas/SRipple/blob/main/verification/WAVEFORMS.md). The 0.6.0 benchmarks use matching damping ratios on land and zero material damping at the seabed. The comparison includes five figures and the results for all 114 traces.

The source folder includes `DEPTH.md`, `docs/DECOMPOSITION.md` and `METHODS.md` for the depth calculations, decomposition and scientific references. Report the software version with your results.


## Help opening a notebook

- **Terminal cannot find `sripple`**. Run `python -m sripple notebook` or `python -m sripple notebook decomposition`.
- **JupyterLab shows a file list**. Open the notebook named in the terminal.
- **Notebook cannot import SRipple**. Select the Python environment where you installed SRipple under **Kernel → Change Kernel**, then run all cells again.

To check your installation, run `python -m sripple --version`. For this release it prints **SRipple 0.6.1**.

## License and citation

Aser Abbas, PhD, PE · University of Rhode Island · GPL-3.0-or-later. Please cite SRipple and the methods you use. The [software DOI](https://doi.org/10.5281/zenodo.25410572) covers the published versions.
