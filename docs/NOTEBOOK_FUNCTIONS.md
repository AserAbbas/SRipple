# Synthetic Simulation controls

Change the visible settings and run the edited cell before continuing. After changing the model or source, restart the kernel and run all cells. To change figures alone, start at Step 5.

## Receiver layout in Step 2

The cross-section shows each signed horizontal position once. The legend gives the receiver count for a single group. For multiple groups it gives the number of unique positions. If any group has different positions, the second panel lists every group with its own count in parentheses. Reading from top to bottom follows the group order in the input cell. All groups are at the same physical surface.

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
| thickness | Finite layer thickness; omit for half-space | m, positive |
| vs, vp | S/P wave speeds | m/s; positive, Vp > sqrt(4/3) Vs |
| density | Mass density rho | kg/m^3, positive |
| ds, dp | S/P material damping ratios | Dimensionless; .02 = 2% |
| water_depth_m | Water depth above seabed | m, positive; None removes water |
| damping_mode | Damping selection | per_material, uniform, elastic |
| uniform_damping | Dp = Ds in uniform mode | Dimensionless |

Explicit dp/ds must lie in [0, .5) and satisfy
Dp >= (4/3)*(Vs/Vp)^2*Ds for nonnegative bulk-modulus loss. Incompatible inputs
raise a clear error. Material constructors use a single supplied ratio for both wave types.
Synthetic simulation requires positive damping in every solid.
Use uniform damping to override the layer values. Elastic materials are unsuitable for synthetic integration.
The four/five-panel preview shows damping in percent, while inputs are ratios.
Depth z=0 is seabed/free surface, positive downward; water lies above it.

## Sensors and geometry

P-SV modal keys: `uz` vertical displacement, `ux` radial horizontal displacement,
`p` seabed water pressure, `exx` inline strain dux/dx (DAS). Pressure needs water.
Love uses `ut`, transverse displacement.

Simulation groups contain `label`, `type`, `x_m` and optional `gauge_length_m`.
Add dictionaries for more groups/types.

| Simulation types | Physical unit |
|---|---|
| vertical_displacement, radial_displacement, transverse_displacement | m |
| vertical_velocity, radial_velocity, transverse_velocity | m/s |
| vertical_acceleration, radial_acceleration, transverse_acceleration | m/s^2 |
| inline_strain | dimensionless |
| strain_rate | 1/s |
| pressure | Pa |

All sources/receivers lie at the seabed/free surface. A transverse force acts in
+y, perpendicular to the x line, and uses transverse sensors with +y positive
on both sides. Both vertical and radial (+x) forces use the other sensor types. A radial receiver is positive outward
on either side. Arbitrary azimuths and buried sources/receivers are not supported.

`x_m` is signed position, with r=abs(x_m-source_x_m). Receivers/gauges cannot
touch the point source. None means point strain. A modal gauge applies
abs(sin(kL/2)/(kL/2)); a synthetic gauge uses
[ux(r+L/2)-ux(r-L/2)]/L and checks convergence of that difference directly.

## Source functions and time records

`pm.prepare_source` offers Ricker, Hann-windowed sine burst, periodic sinusoid,
first derivative Gaussian, Hann-windowed linear chirp, Ormsby and custom.
Its help explains which parameters each waveform uses.

A custom callable receives a 1D seconds array and returns one finite real,
dimensionless value per sample. `peak_force` sets the amplitude after DC removal,
bandlimiting and weak-bin removal. Inspect both requested and used previews.

T/dt must be an even integer. Nyquist=1/(2 dt); the simulation band must lie below
it. A sinusoid must fit an integer number of cycles in T. Every Fourier record
repeats after T, even for a pulse. Increase T and inspect late arrivals to assess
wraparound; do not add a second time delay during synthesis.

`sim.run_simulation` solves only excited frequencies and shares responses across
groups. Velocity/strain rate and acceleration multiply spectra by (-i omega)
and (-i omega)^2. Compatible source shapes, amplitudes and derivatives can reuse
`sim.ResponseCache`. Returned `transfer` is a unit-force base component;
`spectra` and `traces` include the source and chosen derivative.

Synthetic integration requires positive P-wave and S-wave damping in every solid. Specify the ratios for each material or set one uniform ratio in Step 1.

## Display and exports

Use Steps 5 and 6 to change the record and dispersion displays after the response is calculated.

`sim.plot_waterfall` accepts time/position limits, trace/global normalization
and a displayed trace limit. Maps/exports retain physical units and all receivers.

`sim.plot_dispersion` uses trial speeds; it does not measure attenuation. Receiver
spacing limits the displayed frequency band. `min_aperture_wavelengths=1.0` hides
picks with less than one wavelength across the array; trial-grid boundary maxima
are also hidden. Zero disables just the aperture screen. This heuristic is not
a confidence interval. Raw power/picks, screened picks and the mask are saved.
With one to two wavelengths across the aperture, the array wavenumber resolution
(about 2*pi/L) is comparable to the wavenumber itself, so displayed maxima can
still be biased; use 2 or more when markers will be read as dispersion picks.

Exports include executed model/source/sensor settings, units and numerical
diagnostics. Open NPZ files with `np.load(path, allow_pickle=False)`. Numeric
archives are reloaded and checked. Hiding tables changes no calculations/exports.


## Waveform files

Section 7 of synthetic_simulation.ipynb accepts WAVEFORM_FORMATS and WAVEFORM_GROUPS. See [waveform export](../WAVEFORM_EXPORT.md) or use help(pm.export_waveforms) for existing simulations.
