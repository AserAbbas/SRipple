# Wavefield Decomposition

[Preview the three figures and input settings](Decomposition-preview.html) · [Open the notebook](../examples/wavefield_decomposition.ipynb)

Run `sripple notebook decomposition` after installing SRipple. The notebook calls `sripple.decompose_wavefield` directly. It reads no data from a previous simulation.

1. **Check the soil and water.** Copy Step 1 from Synthetic Simulation or edit the same inputs here. Start with `LAYERS = []` for a homogeneous half-space. Add one dictionary per finite layer above `HALFSPACE`. Both notebooks take damping ratios as fractions. Enter `0.0125` for 1.25%. Keep `WATER_DEPTH_M = None` on land or specify a positive water depth in metres.
2. **Check the source and receivers.** Enter `SOURCE_X_M` and the `x_m` coordinates in `RECEIVER_GROUPS`. Keep the vertical source and vertical displacement receivers at zero depth. The plot shows positions. The calculation uses each distinct absolute source–receiver distance once.
3. **Check the sum.** Choose increasing, positive frequencies. The notebook keeps the calculation fixed and checks the sum of the complex contributions against a direct integration. Read the residual and the change on refinement. Gaps are excluded samples.
4. **Explore a receiver.** Select a distance and frequency. The notebook uses the closest computed pair. Use `BODY_WAVES = "separate"` for P and SV or `"combined"` for their complex sum. Both choices preserve damping and the full response. Other poles remain separate.
5. **Save a run.** Set `EXPORT = True`. Each run gets a separate folder with the settings, figures and CSV. Real and imaginary displacement per unit force use m/N. The plotted amplitude uses nm/N. The CSV follows the selected P and SV grouping. The `Direct` rows are the full response.

## How to read the plots

![Amplitude along the array and across frequencies for a land profile](brand/wavefield.png)

The open circles mark the same full amplitude in both plots. The title gives the selected frequency and offset.

- **a · Distance.** Follow the dashed line across receivers at one frequency.
- **b · Frequency.** Follow the dashed line across frequencies at one receiver.

Set `SHOW_DETAILS = True` in Step 4 and rerun the two view cells to add a second row. The first two plots stay in place.

- **c · Leave one term out.** Compare each **Without** bar with **All terms**. A shorter bar means removing the term decreases the amplitude. A longer bar means removing it increases the amplitude. With `REMOVAL_VIEW = "distance"`, the curve shows this change along the array. Positive means more motion after removal.
- **d · Signed contributions.** Positive bars reinforce the motion. Negative bars oppose it. Select `DETAIL_PANEL = "modes"` to see the individual guided modes instead.

**Why can c and d differ?** Waves can reach their peaks at different times. Panel c removes the whole contribution and measures the amplitude left. Panel d measures the part in step with the total. Only the signed contributions in d add to about 100%. Neither plot measures energy.

[Open the notebook](../examples/wavefield_decomposition.ipynb)

## Comparing the two notebooks

Synthetic Simulation starts with Kjartansson damping and a layered seabed. Wavefield Decomposition starts with hysteretic damping and a uniform half-space on land. To compare them, copy all of Step 1, including the reference frequency. Use a vertical point force and vertical receivers at zero depth with matching offsets. Select a frequency present in both runs. Decomposition gives displacement per unit force. Multiply the complex response by the corresponding force spectrum before comparing it with the simulated displacement spectrum.

In this notebook both body-wave displays use the same inclined contour. Choosing `"combined"` adds the P and SV terms after the calculation. The separate Python option `contour="elastic"` uses a different integration path for undamped profiles.

## Compare land and seabed motion

To isolate the effect of water, keep the solids, frequencies and receiver positions fixed. Run once with `WATER_DEPTH_M = None` and again with the water depth, sound speed and density for your site. Rerun from Step 1 each time.

The seabed example below has `SHOW_DETAILS = True`. Both layouts work on land and under water.

![Seabed amplitude plots with the optional removal and signed contribution panels](brand/seabed-components.png)

Under water the force and receivers lie on the seabed. Compare the same frequency and offset in both runs. The full amplitude can change very little even when individual contributions change substantially.

**Other poles** is a signed sum. The guided modes are always reported on the physical sheet. An integration path can move past a guided pole, in which case the branch integral already includes its contribution. SRipple subtracts that residue here to count it once. At frequency index i, `out.crossed_guided_indices[i]` identifies these modes by zero-based index. The path stays fixed. This term also includes other poles exposed by the chosen path. These belong to the coupled system. Do not interpret them as a measured water-only wave. The P and SV terms come from the solid half-space cuts with the water load included. On the elastic path they remain combined. Use the same contour when comparing two profiles.

### Why the notebook uses one integration path

The notebook always computes the separate terms using the inclined branch cuts. The combined view adds P and SV as complex displacements. Their phases can reinforce or cancel. The combined amplitude can therefore be smaller than the sum of the two individual amplitudes.

For numerical comparisons the Python function `decompose_wavefield` still accepts `contour="vertical"` and `contour="elastic"`. Switching paths can redistribute contributions between the branch integrals and other poles. The elastic formulation requires zero damping and returns combined body integrals. Comparing two paths requires including other poles and checking the full response. See [Methods](../METHODS.md) for the formulation and references.

## Python example

~~~python
import sripple as sr

profile = sr.SeabedProfile(
    (), sr.HalfSpace(200., 400., 1800., .0125, .0125), sr.Water(10.)
)
out = sr.decompose_wavefield(profile, [10., 20.], [5., 20., 40.])
print(out.receiver_accepted)
print(out.scholte)
print(out.additional_poles)
print(out.reconstructed - out.total)
~~~

Use `out.guided` and `out.guided_modes` in code that handles land and seabed surveys. The named sums `out.rayleigh` and `out.scholte` are only populated in their respective settings. The direct solution uses an independent integration path. If a sample fails the numerical checks, inspect the diagnostics. The notebook suppresses unaccepted component values.

## Comparison with Dong et al. (2021)

![Published marker estimates and independent phase velocity checks](brand/scholte-check.png)

[Dong et al. (2021), Tables 1 and 2 and Figures 3–4](https://doi.org/10.3390/jmse9080840) describe two elastic seabeds under 100 and 20 m of water. Densities were converted from g/cm³ to kg/m³. Panel (a) pairs the Figure 3 markers and computed speeds by rank. At each frequency the two sets have been displaced vertically for clarity. Horizontal separation represents a speed difference. Panel (b) compares speeds from the two codes for both models in millimetres per second.

The fundamental speeds agree closely with Figure 3. The 50 Hz calculation for Model 1 gives 432.85 m/s offshore and 475.01 m/s on land. The paper reports about 432 and 475 m/s at high frequency. Some higher modes differ from the published markers. At 20 Hz the seventh marker is near 1048 m/s while the two codes both give 969.07 m/s. Changing only the thickness of the 800 m/s layer from the tabulated 50 m to 40 m gives 1048.25 m/s and reduces the largest difference across all 16 markers from 79.09 to 0.59 m/s. The plotted roots are consistent with the 40 m trial. The authors’ original inputs are unknown. Use 50 m to reproduce Table 1.

![Sensitivity to the thickness of the second solid layer](brand/dong-thickness.png)

The comparison above uses approximate marker centers. In a separate test, the first five phase velocities at 10 Hz agree with the KRAKENC values in [Liang et al. (2022), Tables 1 and 2](https://doi.org/10.3390/s22145344) to within 0.0021 m/s. These values describe 3000 m of water over 100 m of basalt and a peridotite half-space. Run `python verification/publication_checks.py` in an empty working directory using the full path to the script. It writes Dong.csv, Liang.csv and interfaces.csv.

SRipple and the independent disba Dunkin solver agree within 0.001 m/s for all 25 paired speeds at 5, 10 and 20 Hz using the tabulated models. That checks dispersion. The paper does not validate the amplitudes of each separated term.

Run `python verification/marine_validate.py marine-results` from an installed source checkout to reproduce the comparison tables and reconstruction checks. The script uses the recorded marker coordinates. It does not require the PDF.

## Short offsets and unequal damping

A contribution that decays rapidly with distance can matter at the nearest receiver even when it is negligible farther away. A nearby zero can also conceal a pole in the initial search. If the reconstructed displacement still fails the checks, SRipple tries additional starting points inside the same contour. The search uses the thickness of the finite layers and the nearest offset to limit its extent. Candidate poles still have to pass the existing refinement and residue checks. Always check `receiver_accepted` before interpreting a split.

For a short-offset test, use the geometry of Dong Model 2 with **added** P and S damping of 2% in the layers and 1% in the half-space. The paper gives an elastic model. At 20 Hz, 5 m offset and 20 m water depth, the relative reconstruction error fell from 0.03934% to 0.000153% with the same inclined cuts. The acceptance limit is 0.01%. Agreement of the sum checks the total displacement. It cannot establish the uniqueness of the separate terms.

## Scope

This calculation covers vertical displacement at the ground surface or seabed from a vertical point force there. Use Synthetic Simulation for the complete response of submerged or buried instruments. This notebook does not split those records, radial motion, pressure or strain. See [methods and citations](../METHODS.md#wavefield-decomposition).


### Thin layers at long wavelengths

When a layer is very thin compared with the wavelength, two numerical solutions inside the layer can become nearly identical. SRipple evaluates their difference in a more stable form and changes the propagation calculation consistently. It searches for additional poles at scales set by both wavelength and layer thickness. Each candidate must pass the residue checks before it contributes to the reconstruction.

For two 5 cm layers over a half-space, the regression test checks 1, 5 and 20 m offsets at 0.05, 0.2 and 1 Hz. It compares each reconstruction with the direct response. The test uses both integration paths. Continue to check `receiver_accepted` for your own model. A small residual measures agreement of the sum, and cannot by itself validate every contribution separately.
