# Synthetic Simulation controls

Change the visible settings and run the edited cell before continuing. After changing the model or source, restart the kernel and run all cells. To change figures alone, start at Step 5.

The dispersion image is enabled by default. The theoretical overlay is off until you select `RUN_MODAL_REFERENCE = True`. When enabled, the P–SV lines follow the same tracked branches in Steps 4 and 6, including intermediate samples used to resolve close modes. The optional theoretical P–SV curves use automatic solver selection. SRipple checks matrix conditioning and the interaction of neighboring modes at each frequency. If a check fails, it repeats that frequency with dense QZ. Automatic mesh refinement uses dense QZ for final confirmation.

Step 6 uses cylindrical steering by default. Set `IMAGE_STEERING = "plane"` to reproduce the earlier image. Choose `IMAGE_WEIGHTING = "sqrt"` to multiply each receiver by the square root of its horizontal distance from the source. The default `"none"` gives equal weights.

With `IMAGE_NORMALIZE_TRACES = True`, each nonzero spectrum has unit magnitude before weighting. In this case square-root weighting emphasizes distant receivers, including any noise they contain. To compensate approximately for cylindrical spreading in recorded amplitudes, use `False` with `"sqrt"`. This cannot correct material loss or separate interfering waves. Rerun Step 6 to update the image, then rerun the save step to export the new result. The waveform solver does not need to run again.

## Receiver layout in Step 2

Check horizontal positions and depths in the cross-section. For one group, the legend gives the receiver count. For identical groups, it gives the number of shared positions. Different layouts add a panel with one row per group in input order. For surveys at depth with up to three groups, the cross-section alone shows the groups by default. Set `SHOW_IDENTICAL_RECEIVER_ROWS = True` to add the rows.

For identical positions, set `SHOW_IDENTICAL_RECEIVER_ROWS = True` to see each group separately. This switch affects the figure only. Reordering a set of positions leaves the comparison unchanged. Receivers on opposite sides of the source have different positions even if the distances are equal.

## Output location

Set `OUTPUT_FOLDER` near the top of the notebook.

    OUTPUT_FOLDER = "my_results"

By default, SRipple creates `outputs` in the current working directory. From the source `examples` folder it uses the project root instead. You can override the default with the environment variable
`SRIPPLE_NOTEBOOK_OUTPUT_PARENT`. An explicit setting takes priority over
that variable. Absolute paths are recommended; relative paths use the kernel's
working directory. The saved path is displayed after export.

Missing directories are created. Each saved run gets a separate child directory
with its workflow name, UTC timestamp and random suffix. Existing runs are
preserved. Changing the path does not move earlier runs. Saving a figure again
within a run can replace that figure; numeric archives reject an existing file.

`ui.resolve_output_folder(output_parent=None)` resolves the parent;
`ui.new_run_folder(name, output_parent=...)` creates one new child.

## Profile inputs

`ui.make_profile(layers, halfspace, ...)` takes finite-layer dictionaries ordered
from the seabed downward and one infinite half-space dictionary. Add dictionaries
to add layers; `LAYERS=[]` means a homogeneous half-space.

| Input | Meaning | Units / choices |
|---|---|---|
| `thickness` | Finite layer thickness. Omit for a half-space. | m, positive |
| `vs`, `vp` | S- and P-wave speeds | m/s, $V_P>\sqrt{4/3} V_S>0$ |
| `density` | Mass density $\rho$ | kg/m³, positive |
| `ds`, `dp` | S- and P-wave damping ratios | Dimensionless. Enter 0.02 for 2%. |
| `water_depth_m` | Water depth above the seabed | m, positive. `None` removes water. |
| `damping_mode` | Damping selection | `per_material`, `uniform`, `elastic` |
| `uniform_damping` | Common ratio $D_P=D_S$ in uniform mode | Dimensionless |

Enter each damping ratio in the range $0\leq D<0.5$. For hysteretic and Kelvin–Voigt damping, nonnegative bulk-modulus loss requires

$$
D_P\geq\frac{4}{3}\left(\frac{V_S}{V_P}\right)^2D_S.
$$

For Kjartansson damping, the program checks the complex moduli at each frequency. See [material damping](../DAMPING_MODELS.md#physical-checks). A single supplied material ratio applies to both wave types. Uniform damping overrides layer values. Select elastic to set every P and S damping ratio to zero for synthetic time records.

The profile preview shows damping as a percentage. Depth $z=0$ is the seabed or ground surface. Depth increases downward, with any water above the solid.

## Sensors and geometry

For P–SV motion, `uz` gives vertical displacement, `ux` radial displacement, `p` acoustic pressure and `exx` inline strain. With water present, a pressure receiver can sit at the seabed (`depth_m = 0`) or in the water (`-WATER_DEPTH_M < depth_m < 0`). Suspended receivers measure pressure only. Along a fixed horizontal axis, point strain is $\varepsilon_{xx}=\partial u_x/\partial x$. For Love waves, `ut` gives transverse displacement.

Each receiver group requires `type` and `x_m`. Use `label` to name the group. Set `depth_m` to one depth for the group or one value per position. Use `gauge_length_m` only for strain and strain rate.

| Simulation types | Physical unit |
|---|---|
| `vertical_displacement`, `radial_displacement`, `transverse_displacement` | m |
| `vertical_velocity`, `radial_velocity`, `transverse_velocity` | m/s |
| `vertical_acceleration`, `radial_acceleration`, `transverse_acceleration` | m/s² |
| `inline_strain` | dimensionless |
| `strain_rate` | s⁻¹ |
| `pressure` | Pa |

The default source and receivers are at the ground or seabed. Set `SOURCE_DEPTH_M` and `depth_m` for other positions. See [depth examples](../DEPTH.md). A transverse force acts in the $+y$ direction, perpendicular to the array. Its sensors measure positive motion along $+y$ on both sides. A vertical force or inline force along $+x$ uses the other sensor types. Radial motion is positive away from the source.

Let $x$ be the signed position in `x_m` and $x_s$ the source position. The receiver offset is $r=\lvert x-x_s\rvert$. A receiver or gauge must stay clear of the source. Set `gauge_length_m` to `None` for point strain.

For a gauge of length $L$ and a mode with wavenumber $k$, the modal strain coefficient is multiplied by

$$
\left|\frac{\sin(kL/2)}{kL/2}\right|.
$$

For a synthetic record, SRipple evaluates the outward displacement $u_r$ at both ends and checks convergence of the average strain directly.

$$
\bar{\varepsilon}_{rr}(r)=\frac{u_r(r+L/2)-u_r(r-L/2)}{L}
$$

## Source functions and time records

`pm.prepare_source` offers Ricker, Hann-windowed sine burst, periodic sinusoid,
first derivative Gaussian, Hann-windowed linear chirp, Ormsby and custom.
Its help explains which parameters each waveform uses.

A custom callable receives a 1D seconds array and returns one finite real,
dimensionless value per sample. `peak_force` sets the amplitude after DC removal,
bandlimiting and weak-bin removal. Inspect both requested and used previews.

For record length $T$ and sample interval $\Delta t$, the sample count $N=T/\Delta t$ must be an even integer. Keep the simulation band below the Nyquist frequency $f_N=1/(2\Delta t)$. A sinusoid must complete an integer number of cycles in $T$. Even a pulse repeats after $T$ in the Fourier record. Increase $T$ and inspect late arrivals to check for wraparound. Source timing is already included in the spectrum.

`sim.run_simulation` solves only excited frequencies and shares responses across groups. At angular frequency $\omega$, the spectral multiplier is $-i\omega$ for velocity and strain rate and $(-i\omega)^2$ for acceleration. Compatible source shapes, amplitudes and derivatives can reuse `sim.ResponseCache`. With mixed hydrophones and solid sensors at depth, the same frequency can require two integrations. The summary separates distinct frequencies from the number of integrations and cache hits. The returned `transfer` is the unit-force response. Both `spectra` and `traces` include the source and chosen derivative.

In Step 1, supply each material’s ratios, choose a uniform ratio, or select **elastic** to remove material damping throughout.

## Display and exports

Use Steps 5 and 6 to change the record and dispersion displays after the response is calculated.

`sim.plot_waterfall` accepts time/position limits, trace/global normalization
and a displayed trace limit. Maps/exports retain physical units and all receivers.

`sim.plot_dispersion` uses trial speeds; it does not measure attenuation. Receiver
spacing limits the displayed frequency band. `min_aperture_wavelengths=1.0` hides
picks with less than one wavelength across the array; trial-grid boundary maxima
are also hidden. Zero disables just the aperture screen. This heuristic is not
a confidence interval. Raw power/picks, screened picks and the mask are saved.
For an array of length $A$, the approximate wavenumber resolution is $\Delta k\approx 2\pi/A$. When the array spans only one or two wavelengths, this is comparable to the wavenumber itself. Peaks can be biased. Use at least two wavelengths across the array when reading markers as dispersion picks.

Exports include executed model/source/sensor settings, units and numerical
diagnostics. Open NPZ files with `np.load(path, allow_pickle=False)`. SRipple checks the original run settings and receiver arrays before saving. If you changed a completed result, rerun the simulation before saving. Numeric archives are reloaded and checked. Hiding tables changes no calculations/exports.


## Waveform files

Section 7 of `synthetic_simulation.ipynb` accepts `WAVEFORM_FORMATS` and `WAVEFORM_GROUPS`. See [waveform export](../WAVEFORM_EXPORT.md) or use `help(pm.export_waveforms)` for existing simulations.

### Interpreting a mode overlay

When the optional modal reference is enabled, Step 6 follows the tracked branches from Step 4. The order of the columns may change with frequency. A gap can mean that tracking was unresolved. The color image and the picked velocities come from the receiver spectra. If different trial velocities tie for the maximum, the automatic pick is left blank. Check the receiver spacing and velocity range before interpreting such a row.

For a custom low-order mesh, compare the actual layer subdivisions as well as phase speed, attenuation and coefficients. If the accuracy check stops, try the automatic mesh first. Saving or plotting a preview does not verify its numerical accuracy.
