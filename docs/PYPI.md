# SRipple

**SRipple 0.6.0**

Use **Synthetic Simulation** to predict what a sensor records on land, in water or below the ground or seabed. Use **Wavefield Decomposition** to see how guided waves and body waves combine in vertical motion at the ground surface or seabed. Both notebooks use the same installation.

## Install and run the notebook

The standard installation includes both notebooks, JupyterLab, IPython, ipykernel, NumPy, SciPy, Matplotlib, disba and ObsPy. These dependencies also install for solver-only use.

Open a terminal in your working folder and run both commands in the same Python environment.

```sh
python -m pip install --upgrade sripple
sripple notebook
```

For the second notebook, run `sripple notebook decomposition`. Each command creates a new copy. Reopen your edited copy to continue working. After an upgrade, make fresh copies for the new version.

| What you want to do | Terminal command |
|---|---|
| Simulate records on land or at the seabed, at depth, or in water | `sripple notebook` |
| Separate vertical motion on land or at the seabed | `sripple notebook decomposition` |

Each launch creates a new editable notebook in your current folder and opens it in JupyterLab. SRipple numbers the copy if the name is already taken. Reopen an existing notebook to resume your work. To save a copy without opening JupyterLab, append `--copy-only`. Choose an existing folder with `--directory "My project"`. If the terminal cannot find the command, use `python -m sripple notebook decomposition` or `python -m sripple notebook`.

Check that `python -m sripple --version` prints **SRipple 0.6.0**. In JupyterLab, select the kernel for that environment and choose **Restart Kernel and Run All Cells**. If JupyterLab opens the file browser, select the file whose full path the command printed.

**If the notebook cannot find SRipple**, check the selected kernel first. In a temporary cell, run `import sys; print(sys.executable)` to see which Python it uses. Select the environment where you installed this build and restart the kernel before running the remaining cells.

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

The source folder includes `DEPTH.md`, `docs/DECOMPOSITION.md` and `METHODS.md` for the depth calculations, decomposition and scientific references. Report the software version with your results.


## License and citation

Aser Abbas, PhD, PE · University of Rhode Island · GPL-3.0-or-later. Please cite SRipple and the methods you use. The [software DOI](https://doi.org/10.5281/zenodo.25410572) covers the published versions.
