# SRipple

SRipple models seismic waves in horizontally layered elastic and viscoelastic media. Use the **Synthetic Simulation** notebook to define a soil profile, set the source and receiver positions, simulate waveforms, and inspect a dispersion image.

Step 6 uses cylindrical steering by default. Set `IMAGE_STEERING = "plane"` to reproduce the earlier image. Choose `IMAGE_WEIGHTING = "sqrt"` to multiply each receiver by the square root of its horizontal distance from the source. The default `"none"` gives equal weights.

## Install and run the notebook

Open a terminal in the folder where you want to work. Run these commands in the same Python environment.

```sh
pip install sripple
sripple notebook
```

The first command installs SRipple, JupyterLab and the dependencies for plotting, theoretical modes and waveform export. The second saves a fresh copy of `synthetic_simulation.ipynb` in your folder and opens it in JupyterLab. If the name is taken, SRipple adds a number to the new copy. To resume your work, reopen the file you edited.

**Upgrading from an earlier version?** Run `pip install --upgrade sripple` first. Your saved notebooks keep their original settings and code. Run `sripple notebook` to get the matching example.

To save a copy without launching JupyterLab, run `sripple notebook --copy-only`. To choose an existing folder, use `sripple notebook --directory "My project"`. If the command is unavailable, use `python -m pip install --upgrade sripple` and `python -m sripple notebook` with the same Python interpreter.

Select the kernel for the environment where you installed SRipple. Choose **Restart Kernel and Run All Cells**. Check the soil profile, receiver geometry, and source spectrum before interpreting the records. To model a site on land, set `WATER_DEPTH_M = None` and leave the pressure receivers disabled.

## Python library

- Calculate phase velocity, spatial attenuation, and modal coefficients for Rayleigh, Scholte, and Love waves.
- Simulate vertical, radial, and transverse point forces on land or at the seabed.
- Choose hysteretic, Kelvin–Voigt, or Kjartansson constant-Q damping.
- Save records as NumPy NPZ or export to CSV, SEG-2 (.dat), miniSEED, and SU when the format supports the acquisition settings.

## Citation and license

If you use SRipple in your research, teaching, or professional consulting, please cite the version you used.

Abbas, A. (2026). *SRipple* (Version 0.5.2) [Computer software]. Zenodo (all versions). [https://doi.org/10.5281/zenodo.25410572](https://doi.org/10.5281/zenodo.25410572)

The first notebook cell lists technical references for each calculation. SRipple is distributed under the [GNU General Public License, version 3 or later](https://www.gnu.org/licenses/gpl-3.0.html).

[Source repository](https://github.com/AserAbbas/sripple) · [Aser Abbas](https://www.aserabbas.com/)
