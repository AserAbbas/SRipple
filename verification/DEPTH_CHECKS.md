# Check of buried waveforms

This check compares two ways of calculating the same vertical displacement. SRipple integrates over horizontal wavenumber and synthesizes the time record. A separate axisymmetric finite-difference program advances the equations of motion directly in radius, depth and time. Both calculations use a three-dimensional point force. The finite-difference program was written for this check. It shares no response, damping, transform or source-generation routine with SRipple.

## What was compared

The vertical force is 6 m below ground or seabed. Its Ricker pulse peaks at 1 N at 60 ms and has a central frequency of 22 Hz. Four receivers have (offset, depth) in metres of (4, 4), (8, 6), (12, 8) and (8, 12). The second receiver is at source depth. The last is in the half-space.

| Medium | Thickness | Vs (m/s) | Vp (m/s) | Density (kg/m³) |
|---|---:|---:|---:|---:|
| Optional lossless water | 8 m | 0 | 1500 | 1000 |
| Soil | 10 m | 250 | 450 | 1800 |
| Half-space | Infinite | 350 | 650 | 2000 |

Both solids use Kelvin–Voigt damping with P and S damping ratios of 0.002 at 22 Hz. SRipple uses a 120 Hz upper frequency, a 4 s record and a relative integration tolerance of 1e-5. Changing the record duration from 2 s to 4 s changed the individual traces in the comparison window by less than 0.000001%.

## Results

Each number is the largest relative difference across the four receivers. For each trace we used 100 times the Euclidean norm of the difference divided by the norm of the SRipple trace. We compared all 361 samples between 0 and 180 ms at 0.5 ms intervals, with no gain correction, time shift or selection of arrivals. The last column checks the effect of the water by subtracting the land trace from the water trace in each code first.

| Grid spacing | Land | With water | Change due to water |
|---:|---:|---:|---:|
| 0.500 m | 5.612% | 5.838% | 5.159% |
| 0.250 m | 1.348% | 1.417% | 1.250% |
| 0.125 m | 0.324% | 0.348% | 0.310% |

The differences decreased with each refinement. This supports the predicted timing and amplitudes for the two profiles. The results describe agreement between codes. They do not establish an accuracy bound for SRipple. Horizontal forces, hydrophone pressure, other damping laws and later arrivals require separate tests.

## Reproduce the check

From the extracted source, with SRipple installed, install NumPy, Numba and Matplotlib in the same environment. Run `python verification/compare_depth_fd.py comparison` with a new output directory. The program writes a PDF, PNG, CSV and NPZ. The arrays store time in seconds, distances in metres and displacements in metres. Keys ending in sr2 and sr4 identify the SRipple record lengths in seconds. The fd suffix gives the grid spacing in millimetres. Rows are time samples and columns are receivers.

The finite-difference calculation uses a staggered cylindrical grid and a vertical load over the central disk of radius half a cell. Normal motion is shared at the water–solid interface, with zero shear traction and a zero-traction top boundary. The radial extent is 75 m on land and 150 m with water. The bottom is 75 m below ground. The earliest side and bottom returns estimated from the fastest wave speeds lie beyond the comparison window. Internal substeps divide each sample interval so that Vp(max) times the time step divided by spacing is at most 0.35. The implementation in this folder is a limited test problem, with fixed geometry and mesh choices.

## Regression checks

Run `python -m pytest tests/test_depth.py` with the test extras installed. The same-depth regression compares a line of receivers at 1, 5, 30 and 80 m offset against four separate calculations. The integration tests exercise both signs of the imaginary argument. The scaling follows SciPy's definitions of [hankel1e](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.hankel1e.html) and [hankel2e](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.hankel2e.html).

The [notebook checks](https://github.com/AserAbbas/SRipple/blob/main/verification/check_notebooks.py) compare both installed examples with the [reference arrays](https://github.com/AserAbbas/SRipple/tree/main/verification/python_reference). For independent surface and seabed comparisons, see [EDT and SPECFEM2D](WAVEFORMS.md).
