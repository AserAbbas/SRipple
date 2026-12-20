# SRipple

SRipple models seismic waves in horizontally layered elastic and viscoelastic media. Use the **Synthetic Simulation** notebook to define a soil profile, set the source and receiver positions, simulate waveforms, and inspect a dispersion image.

Step 6 uses cylindrical steering by default. Set `IMAGE_STEERING = "plane"` to reproduce the earlier image. Choose `IMAGE_WEIGHTING = "sqrt"` to multiply each receiver by the square root of its horizontal distance from the source. The default `"none"` gives equal weights.

## Install and run the notebook

In the Python environment you will use for JupyterLab, install SRipple with the notebook dependencies. If you are upgrading, copy the new notebook as well. Existing notebook files stay unchanged.

```sh
python -m pip install --upgrade "sripple[notebook]==0.5.1"
```

In a writable folder, start Python and run the following to copy the bundled notebook. The command stops if the file already exists.

```python
from importlib.metadata import distribution
from pathlib import Path

name = "synthetic_simulation.ipynb"
files = distribution("sripple").files or []
notebook = next(f for f in files if f.as_posix().endswith("share/sripple/examples/" + name))
data = notebook.locate().read_bytes()
with Path(name).open("xb") as output:
    output.write(data)
```

Exit Python and start JupyterLab in that folder.

```sh
python -m jupyterlab synthetic_simulation.ipynb
```

Select the kernel for the environment where you installed SRipple. Choose **Restart Kernel and Run All Cells**. Check the soil profile, receiver geometry, and source spectrum before interpreting the records. To model a site on land, set `WATER_DEPTH_M = None` and leave the pressure receivers disabled.

## Python library

For calculations without the notebook, install the base package with `python -m pip install sripple`. To add the optional waveform export dependencies, install `sripple[waveforms]`.

- Calculate phase velocity, spatial attenuation, and modal coefficients for Rayleigh, Scholte, and Love waves.
- Simulate vertical, radial, and transverse point forces on land or at the seabed.
- Choose hysteretic, Kelvin–Voigt, or Kjartansson constant-Q damping.
- Save records as NumPy NPZ or export to CSV, SEG-2 (.dat), miniSEED, and SU when the format supports the acquisition settings.

## Citation and license

If you use SRipple in your research, teaching, or professional consulting, please cite the version you used.

Abbas, A. (2026). *SRipple* (Version 0.5.1) [Computer software]. Zenodo (all versions). [https://doi.org/10.5281/zenodo.25410572](https://doi.org/10.5281/zenodo.25410572)

The first notebook cell lists technical references for each calculation. SRipple is distributed under the [GNU General Public License, version 3 or later](https://www.gnu.org/licenses/gpl-3.0.html).

[Source repository](https://github.com/AserAbbas/sripple) · [Aser Abbas](https://www.aserabbas.com/)
