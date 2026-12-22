# Waveform comparisons

[Download the overview and five figures (PDF)](SRipple-waveforms.pdf) · [View results for all 114 traces (CSV)](waveform-differences.csv)

We compared **SRipple 0.6.0** with EDT on land and SPECFEM2D at the seabed. SRipple and EDT used the same damping ratios in each soil layer. For all three seabed profiles, SRipple and SPECFEM2D used **zero material damping** in the sediments and water.

| Reference | Profiles | Traces | Median relative RMS difference | Largest relative RMS difference |
| --- | ---: | ---: | ---: | ---: |
| EDT on land | 2 | 96 | 0.0000392% | 0.000326% |
| SPECFEM2D at the seabed | 3 | 18 | 0.0261% | 0.119% |

For each trace, we divided the root mean square (RMS) of the displacement difference by the RMS of the reference record and multiplied by 100. We used the full records without fitting a time shift or an amplitude scale. Each figure shows vertical and radial displacement at offsets of 8, 20 and 32 m.

## Land · EDT

A 2 kN vertical point force acts at the ground surface. The Ricker pulse has a peak frequency of 33.3 Hz. The statistics include both displacement components at all 24 receivers, spaced 2 m apart from 2 to 48 m. Each record lasts 8 s.

[![Normally dispersive soil. Surface receivers R04, R10 and R16 at 8, 20 and 32 m.](land-nd.png)](land-nd.png)

[![Inversely dispersive soil. A slower middle layer produces a longer wave train.](land-id.png)](land-id.png)

## Seabed · SPECFEM2D

The 10 kN vertical point force and all three receivers sit on the seabed. The Ricker pulse has a peak frequency of 20 Hz. Each record lasts 0.36 s. SRipple used its elastic solution for P and S waves. SPECFEM2D used an axisymmetric mesh with attenuation disabled. We used the same sampling times and displacement directions in both codes.

[![Soft sediments under 8 m of water. Receivers R01, R02 and R03 sit on the seabed.](seabed-soft.png)](seabed-soft.png)

[![Stiff sediments under 16 m of water. Vertical and radial displacement at three offsets.](seabed-stiff.png)](seabed-stiff.png)

[![Inversely dispersive seabed under 12 m of water. A slow layer lies between two faster materials.](seabed-id.png)](seabed-id.png)

The largest difference (0.119%) occurred in the radial displacement at 32 m in the soft sediments. These three comparisons check elastic wave propagation and water–soil coupling. They do not test material damping. A [separate comparison](DEPTH_CHECKS.md) checks a buried vertical force.

## Running an elastic simulation in SRipple 0.6.1

In **Synthetic Simulation**, set `DAMPING_MODE = "elastic"` and rerun from Step 1. In Python, pass `profile.elastic()` and set `damping=0`. Explicit material damping ratios take precedence over the default, so setting `damping=0` alone may leave some layers damped. Check for late arrivals by repeating the simulation with a longer record.

## Code citations

- **SRipple 0.6.0** — [Abbas (2026), SRipple](https://doi.org/10.5281/zenodo.25410572) · [Source code](https://github.com/AserAbbas/SRipple/tree/v0.6.0)
- **EDT** — [Schevenels, François & Degrande (2009), *EDT: An ElastoDynamics Toolbox for MATLAB*](https://doi.org/10.1016/j.cageo.2008.10.012)
- **SPECFEM2D 8.1.0** — [Komatitsch et al. (2023), SPECFEM2D](https://doi.org/10.5281/zenodo.10415228) · [Source revision](https://github.com/SPECFEM/specfem2d/tree/abf3196e3192af3343f2b402c82f34205577e672)
- **SPECFEM2D methods** — [Komatitsch & Tromp (1999), spectral elements](https://doi.org/10.1046/j.1365-246x.1999.00967.x) · [Bottero et al. (2016), axisymmetry](https://doi.org/10.1121/1.4965964) · [Xie et al. (2014), absorbing boundaries](https://doi.org/10.1093/gji/ggu219)
