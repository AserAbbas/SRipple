# Sources and receivers at depth

SRipple 0.6.0 supports point sources and receivers in horizontally layered media. Run the surface example first to confirm installation. In Step 2, edit the two depth settings and rerun the notebook. The program checks for the correct version before solving.

## Elastic waveforms

With zero loss, guided waves can produce poles on the real wavenumber axis. SRipple follows the outgoing contour below those poles and checks both quadrature refinement and tail extension. It adds no damping. This applies at the surface, at the seabed and at depth. A single zero P or S ratio is sufficient to select this integration path. For damped surface models, automatic selection compares the estimated grid work with the smaller of the user limit and two million samples. Very low loss, close receivers, large array extent and rapidly oscillating pressure integrals can also lead to contour integration. The choice affects the integration path only. Explicit material damping remains in the equations.

For a cross-check, request `integration="contour"` in `synthetic_sensor_records`. For positive damping at the surface, `integration="split"` requests separate real grids for the poles and the tail. Both paths check convergence and respect the sample limit. Read the returned `method` for each frequency.

On the real axis, positive and negative contributions can cancel over one interval even when the remaining integral is significant. SRipple requires two consecutive range extensions below the requested tolerance before accepting the tail. Allow at least two range refinements when using an adaptive real grid. If a run reaches its limit, check the geometry and compare with the contour option. The tolerance measures changes under refinement. It does not guarantee a bound on the error of every trace.

At very large horizontal wavenumber the P and SV displacement columns can become nearly parallel. Subtracting the two responses directly then loses precision. SRipple instead forms a scaled combination of these columns and transforms the propagation through each layer in the same coordinates. This preserves the boundary conditions and the physical wave speeds.

## Choose the positions

All coordinates are in metres. Enter the **horizontal** location x and the **depth** z separately. The solver calculates the response in the layered medium using both coordinates. Entering the sloping distance as x would give a different experiment.

| Position | z |
|---|---|
| Land surface or seabed | 0 |
| 6 m below ground or below the bed | 6 |
| Hydrophone 2 m above the bed | −2 |
| Hydrophone 3 m below the water surface in 10 m of water | −7 |

**A downhole survey.** Change only these settings in Step 2. Replace the default receiver list with the list below. A vertical array uses the same x repeatedly.

~~~python
SOURCE_X_M = 0.
SOURCE_DEPTH_M = 0.
SOURCE_DIRECTION = "vertical"
RECEIVER_GROUPS = [
    dict(label="Borehole", type="vertical_displacement",
         x_m=[3.] * 12, depth_m=np.arange(2., 25., 2.)),
]
~~~

**Crosshole.** Keep the receiver string above and set SOURCE_DEPTH_M to 8. The 8 m receiver has the same depth as the source, separated horizontally by 3 m. To model a higher or lower shot, change only the source depth. A single receiver at a specified depth also works.

**Offshore.** Set WATER_DEPTH_M to 10 in Step 1. A negative source depth means a submerged point force. Use pressure in water and motion in the solid. Set SOURCE_DEPTH_M to zero to place the force on the bed.

~~~python
SOURCE_X_M = 0.
SOURCE_DEPTH_M = -4.
SOURCE_DIRECTION = "vertical"
RECEIVER_GROUPS = [
    dict(label="Hydrophones", type="pressure", x_m=[2., 6., 10.], depth_m=-3.),
    dict(label="Buried sensors", type="vertical_displacement", x_m=[2., 6., 10.], depth_m=2.),
]
~~~

Use `depth_m` as a scalar for a horizontal line or provide a matching list of depths. Each group can contain a vertical string or distinct horizontal coordinates. For multiple boreholes use separate groups. Vertical strings sort by depth. Other groups sort by x with the corresponding depths. Check the geometry plot before solving. Each source and receiver must have a different (x,z) pair. A hydrophone must be below the pressure-release surface. Depth zero always selects the solid surface for forces and motion, or the water side of the bed for pressure.

## Check the geometry before solving

![A force 3 m below the seabed, three borehole receivers and three hydrophones](docs/brand/depth.png)

For this example the water is 10 m deep. The star is 3 m below the seabed. The three blue receivers lie on the source axis, at different depths from the force. The orange hydrophones are 2 m above the seabed, or 8 m below the water surface. To reproduce the figure, keep the default profile and replace the Step 2 geometry with the following settings.

~~~python
SOURCE_X_M = 0.
SOURCE_DEPTH_M = 3.
SOURCE_DIRECTION = "vertical"
RECEIVER_GROUPS = [
    dict(label="Borehole", type="vertical_displacement",
         x_m=[0.] * 3, depth_m=[1., 2., 6.]),
    dict(label="Hydrophones", type="pressure",
         x_m=[4., 7., 11.], depth_m=-2.),
]
~~~

Use the borehole traces to compare arrivals above and below the source. Only the hydrophones span a horizontal aperture for a dispersion image. Compare timing across groups, keeping displacement in metres and pressure in pascals.

## Python interface

~~~python
import sripple as sr
soil = sr.SeabedProfile(
    (sr.Layer(5., 160., 340., 1750., .02, .02),),
    sr.HalfSpace(320., 660., 1950., .02, .02),
    sr.Water(10.), damping_model="kjartansson", reference_frequency_hz=20.)
pulse = sr.prepare_source(frequency=20., max_frequency=80., sample_interval=.001,
                          record_duration=1., center_time=.15, peak_force=1000.)
f = pulse.active_frequencies
H, info = sr.synthetic_sensor_records(
    soil, f, [0., 0., 0.], source_depth_m=2., receiver_depth_m=[4., 6., 8.],
    components=("uz",), return_info=True)
t, motion, spectrum = sr.synthesize_source_records(H["uz"], f, pulse, profile=soil)
~~~

The transfer arrays have frequency along rows and receiver along columns. The time records have time along rows. A solid force acts vertically (+z), radially (fixed +x) or transversely (+y). Record vertical displacement `uz`, outward motion `ux`, inline strain `exx` or water pressure `p` with vertical and inline forces. Select `ut` for a transverse force. Supply signed x offsets for a radial force. At zero horizontal separation the radial component uses the positive-x limit. A finite horizontal gauge must remain entirely on one side. Use a separate pressure call for suspended hydrophones when requesting solid motion through the Python interface. The notebook groups these calls automatically.

**Water sources.** A point force in water is a dipole in newtons. The notebook applies its force waveform in newtons. For an omnidirectional source use the separate Python option below. It models a unit rate of volume injection, in cubic metres per second, with positive flow into the fluid.

~~~python
P = sr.synthetic_sensor_records(
    soil, [10., 20., 30.], [3., 6., 9.], source_depth_m=-4.,
    receiver_depth_m=-2., source_direction="monopole", components="p")["p"]
pressure_amplitude_pa = abs(P) * 1.e-4  # harmonic volume rate of 0.0001 m³/s
~~~

Use the actual volume-rate spectrum to synthesize a monopole record. A force amplitude in N cannot be substituted for a volume rate. The fluid carries no shear stress. An inline row has no acoustic signal for a transverse water dipole.

## What the calculation does

**Two sides of a buried source.** Follow one frequency and one horizontal wavenumber. A wave can leave a buried source both upward and downward. The layers on each side resist motion. SRipple first finds a traction–displacement matrix for each side. The lower calculation starts with outgoing waves in the half-space. The upper calculation starts with a traction-free surface or an acoustic water load. At each contact the solver matches displacement and traction and uses decaying factors across the layer. The upward side is calculated in a reflected vertical coordinate. With $D=\mathrm{diag}(1,-1)$, a point force F on the source plane gives

$$
(Z_{\mathrm{lower}} + D Z_{\mathrm{upper}} D) u_s = -F .
$$

The sign follows from traction just below minus traction just above equalling −F, using a common downward normal. The solver stores the maps from each layer face to the next. Starting with the source displacement it recovers the motion at the requested depths without injecting another force. A receiver inside a layer simply splits it into two pieces of the same material. The transverse shear calculation uses the corresponding scalar equation. Horizontal forces include both coupled P–SV and SH motion after projection onto the receiver line.

**Water.** Let $y$ increase downward from the water surface, with water depth $H$ and time convention $e^{-i\omega t}$. Define $\nu^2=k^2-(\omega/c)^2$. For motion of the bed alone the pressure is

$$
p(y)=\frac{\rho\omega^2\sinh(\nu y)u_z(0)}{\nu\cosh(\nu H)}.
$$

This gives zero pressure at the top and continuity of normal motion at the bed. For a water source we first solve the rigid-bed acoustic problem, then apply its pressure to the moving solid and add the response to bed motion. The scalar Green function satisfying G″ − ν²G = δ is

$$
G = -\frac{\sinh(\nu y_{min})\cosh(\nu (H-y_{max}))}{\nu\cosh(\nu H)} .
$$

Here min and max refer to the source and receiver y coordinates. The pressure kernels for a vertical force, a longitudinal force and a volume rate are $-\partial G/\partial y_s$, $ikG$ and $i\omega\rho G$. These expressions follow by substituting the force or volume source into linear acoustic momentum and continuity. The code uses bounded exponentials. At equal depth a dipole uses the mean of its two limits away from the singular source point.

**From wavenumbers to a trace.** Ordinary damped surface runs use real-axis grids. At depth and in the contour cases described above, SRipple integrates along a smooth contour below the outgoing poles. Beyond 2.4 times the largest nominal bulk wavenumber it either keeps a real, vertically decaying tail or decomposes each Bessel function into two Hankel functions and rotates the two tails in opposite directions. This helps at equal depth where vertical separation gives no decay. The quadrature and contour parameters are implementation choices. It checks spacing and range changes separately. Read `step_change`, `range_change` and `n_k` in the diagnostics. The latter counts evaluated wavenumber nodes, including refinements. Checks estimate numerical convergence, without establishing a universal error bound. A stricter tolerance and a longer record are useful independent checks.

**Background.** [Kennett and Kerry (1979)](https://doi.org/10.1111/j.1365-246X.1979.tb06779.x) treat reflection and transmission above and below a buried source. [Kennett (1980)](https://doi.org/10.1111/j.1365-246X.1980.tb04299.x) describes Fourier–Bessel synthesis of seismograms. [Jiang et al. (2025), Eqs. 5–7](https://doi.org/10.1186/s40623-025-02164-2) describe half-space impedance and an upward recursion. [Dahl, Lecture 28](https://oalib-acoustics.org/website_resources/xxeducation/Dahl_Applied_Acoustics_2022/Lectures%2026-27-28.pdf) discusses the depth-dependent acoustic Green function. See [DLMF 10.4](https://dlmf.nist.gov/10.4) for Bessel and Hankel relations. The two-sided implementation, fluid source normalization, quadrature and tests are specific to this development build.

## Scope and checks

- This is a model of ideal points in horizontally layered, isotropic ground with elastic or damped solids. There is no casing, borehole fluid, instrument coupling, lateral heterogeneity or general source azimuth. Water is one lossless acoustic layer.
- The optional modal reference, decomposition and legacy `synthetic_vertical_records` entry point remain surface calculations. Keep RUN_MODAL_REFERENCE off for depth runs. Horizontal dispersion imaging is skipped for a changing receiver depth or a zero offset. A fixed-depth image still measures apparent horizontal propagation.
- Native NPZ stores `group_i_depth_m`. JSON stores `source_depth_m`. Keep the waveform manifest with CSV, SEG-2, SU and miniSEED exports. Depth is part of each channel description in the manifest. SU uses elevations relative to the solid surface. CSV labels include receiver z for depth runs.
- Run `python -m pytest tests/test_depth.py` from the extracted source with the test extras installed. Checks cover independent interface equations, the deep homogeneous limit, displacement reciprocity, acoustic source derivatives, the water surface, surface limits, cache isolation and exported geometry. See the [time-domain comparison](verification/DEPTH_CHECKS.md) for two profiles with a buried vertical force. Field validation remains open.

