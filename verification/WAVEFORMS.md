# Waveform comparisons

[Download the five figures as a PDF](SRipple-waveforms.pdf)

Compare **SRipple 0.5.2** with EDT on land and SPECFEM2D at the seabed. Each figure shows the same three offsets, 8, 20 and 32 m. No trace was shifted or rescaled to fit.

| Reference | Profiles | Traces | Median difference | Largest difference |
| --- | ---: | ---: | ---: | ---: |
| EDT on land | 2 | 96 | 0.000115% | 0.000962% |
| SPECFEM2D at the seabed, nearly elastic | 3 | 18 | 0.193% | 0.541% |

The percentages compare the full records. Smaller values mean closer agreement.

## Land · EDT

SRipple uses the damping ratios in the [EDT](https://bwk.kuleuven.be/bwm/edt) files provided by Mojgan Gharakhanlou.

[![Normally dispersive soil. Surface receivers R04, R10 and R16 at 8, 20 and 32 m.](land-nd.png)](land-nd.png)

[![Inversely dispersive soil. The slower middle layer produces a longer wave train at receiver R16.](land-id.png)](land-id.png)

## Seabed · SPECFEM2D

The source and receivers sit on the seabed. SPECFEM2D uses an axisymmetric mesh and elastic soil. SRipple requires positive damping for waveforms and uses **0.02%** here. The differences include this mismatch.

[![Soft sediments under 8 m of water. Seabed receivers R01, R02 and R03 at 8, 20 and 32 m.](seabed-soft.png)](seabed-soft.png)

[![Stiff sediments under 16 m of water. Vertical and radial displacement at all three receivers.](seabed-stiff.png)](seabed-stiff.png)

[![Inversely dispersive seabed under 12 m of water. A slower middle layer separates two faster materials.](seabed-id.png)](seabed-id.png)

**Limit of the comparison.** The nearly elastic test checks wave propagation and water–soil coupling. A separate soft-seabed test with a nominal quality factor of 50 gave differences of **17.9–70.9%** across six traces. SRipple used Kjartansson damping and stock SPECFEM2D used three relaxation mechanisms. The damping comparison remains unresolved.

## Code citations

- **SRipple 0.5.2** — [Abbas (2026), SRipple](https://doi.org/10.5281/zenodo.25410572) · [Source code](https://github.com/AserAbbas/SRipple/tree/v0.5.2)
- **EDT** — [Schevenels, François & Degrande (2009), *EDT: An ElastoDynamics Toolbox for MATLAB*](https://doi.org/10.1016/j.cageo.2008.10.012)
- **SPECFEM2D 8.1.0** — [Komatitsch et al. (2023), SPECFEM2D](https://doi.org/10.5281/zenodo.10415228) · [Source revision](https://github.com/SPECFEM/specfem2d/tree/abf3196e3192af3343f2b402c82f34205577e672)
- **SPECFEM2D methods** — [Komatitsch & Tromp (1999), spectral elements](https://doi.org/10.1046/j.1365-246x.1999.00967.x) · [Bottero et al. (2016), axisymmetry](https://doi.org/10.1121/1.4965964) · [Xie et al. (2014), absorbing boundaries](https://doi.org/10.1093/gji/ggu219)
