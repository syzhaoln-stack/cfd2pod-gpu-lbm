# Archived cylinder force histories

These four CSV files are full outputs from the project's earlier GPU runs on the canonical 16-cells-per-diameter grid. Recompute their statistics on a CPU from the repository root.

```bash
python -m cfd2pod_lbm.validation --input examples/traces --re 20 40 100 200
```

## Case and sampling

The cylinder diameter is (D), the terminal inlet velocity is (U), and Re uses (UD/ν). The domain is 40 by 30 diameters with the cylinder centered at (10, 15) diameters, giving 640 by 480 cells and one periodic spanwise layer. Lattice speed is 0.05. The initial velocity rises from zero with a half cosine over 2.5 convective times. A small transverse perturbation at the end of the ramp seeds wake asymmetry. The cylinder uses interpolated Bouzidi reflection and two-relaxation-time collision. The outer boundary uses slip at the top and bottom and damping near the streamwise boundaries.

Each trace contains 1,000 samples of dimensionless time, drag, lift and pitching moment. Forces use a fixed terminal dynamic pressure and diameter. Positive lift points upwards and positive moment is clockwise about the cylinder centre. Each sample averages the adjacent two step loads then records every 80 steps. Half-step centering puts the first time stamp at 0.2484375 and the last at 249.9984375. The comparison uses the final 400 samples in the nominal 150–250 convective-time interval. Lift RMS below means the root mean square of lift fluctuations about their window mean.

## Reproduced values and screening criteria

| Re | Archived mean drag | Archived lift RMS | Archived St | Reference mean drag | Reference lift RMS | Reference St |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 2.14931 | 0.0000021 | — | 2.20 | — | — |
| 40 | 1.60192 | 0.0000038 | — | 1.62 | — | — |
| 100 | 1.39217 | 0.23184 | 0.16842 | 1.383 | 0.2224 | 0.1719 |
| 200 | 1.37819 | 0.43348 | 0.20078 | 1.389 | 0.4678 | 0.2024 |

Mean drag and St targets are from the OpenLB simulations of Karasuer and Sezer-Uzol. The independent lift RMS targets use the two-dimensional simulations of Qu and colleagues. The grid, outer boundaries and averaging times differ among the studies. [Karasuer and Sezer-Uzol (2024)](https://doi.org/10.5281/zenodo.11619627) · [Qu et al. (2013), Table 3](https://publications.lib.chalmers.se/records/fulltext/180053/local_180053.pdf#page=19)

The checker applies **project-defined screening tolerances** to these four configurations. Mean drag must be within 5% of its reference and absolute mean lift at most 0.02. At Re=20 and 40 the final-window drag standard deviation and lift RMS must each be at most 0.005. At Re=100 and 200, lift RMS must be within 10% of reference and St within 5%. St is the reciprocal of the mean period between successive upward crossings of the mean-subtracted lift, using linear interpolation and at least five crossings. Moment is recorded for inspection. No moment reference is used in the screen.

Re=200 is a **two-dimensional numerical comparison**. Three-dimensional cylinder wake instability occurs around Re=188.5 for an unconfined cylinder. [Barkley and Henderson (1996)](https://doi.org/10.1017/S0022112096002777)
