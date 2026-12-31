# MSRE: R-Z diffusion against OpenMC, and the coupled steady state

## Diffusion against OpenMC on the same model

`generate_xs.py --detailed` runs the detailed MSRE model (`../msre_openmc/detailed.py`) once at
911 K, once with the fuel 100 K hotter and once with the graphite 100 K hotter, and tallies
8-group (CASMO-8) cross sections in 5 axial x 6 radial regions (`minor/data/msre_xs_detailed.npz`).
Without the flag it does the same with the simplified model (`msre_xs.npz`), in about 20 minutes.
`run.py` solves R-Z diffusion with the detailed table (`results.toml`) and needs no OpenMC.

| Quantity | Diffusion | OpenMC |
|---|---|---|
| keff (78 x 118 cells) | 1.0276 | 1.0276 |
| Fuel temperature coefficient, 1e-5/K | -7.76 | -6.7 (this run), -7.10 ± 0.19 (five seeds) |
| Graphite temperature coefficient, 1e-5/K | -5.44 | -4.9 (this run), -5.14 ± 0.12 (five seeds) |
| Power in 10 x 10 bins over the graphite, rms difference (mean 1) | 0.085 | |
| Largest difference in one bin | 0.28 | |
| Peak power over mean | 2.12 | 2.20 |

keff changes by 0.2 % between 39 x 59 and 156 x 236 cells, more than the difference from OpenMC,
so the close agreement is partly a cancellation: the diffusion model ends with vacuum at the
vessel and does not see the thermal shield. The power shapes agree except in the central bins,
where OpenMC sees the three rod thimbles and the diffusion model only a smeared ring of 10.4 cm.
The coefficients are stronger than OpenMC's by 3.5 (fuel) and 2.5 (graphite) standard errors of
the five-seed means. The experiment is 2.7 % below; see `../msre_openmc`.

`compare_detailed.py` (`results_detailed.toml`) solves R-Z with both tables:

| Quantity | Simplified table | Detailed table (default) |
|---|---|---|
| keff, diffusion (generating OpenMC run) | 1.0504 (1.0439) | 1.0276 (1.0276) |
| Fuel, graphite coefficient, 1e-5/K | -7.35, -5.20 | -7.76, -5.44 |
| Power defect at 10 MW | 409 pcm | 420 pcm |

## Coupled steady state

`run_coupled.py` (`results_coupled.toml`): circulating precursors with the loop outside the
vessel, flow split between the graphite channels and the gap at the core can, salt and graphite
temperatures, cross-section feedback.

| Quantity | MINOR |
|---|---|
| Reactivity lost by circulation at 1200 gpm | 237 pcm (measured 209 ± 11 pcm) |
| Reactivity lost from zero to 10 MW | 420 pcm |
| Outlet temperature at 10 MW, inlet 908 K | 938 K |
| Hottest salt, hottest graphite | 957 K, 978 K |
| Flow through the gap at the core can | 10 % |

The measured value is the control rod worth that held the reactor critical after pump start-up
(`minor/data/benchmarks/msre_pump.toml`). MINOR is 13 % high, 2.5 standard deviations (2.0 with the simplified table). The design
calculation of ORNL-TM-730 expected about 300 pcm. Nothing was adjusted.

The loss depends on how long the salt stays outside the region with neutrons (39 x 59 cells):

| Time outside the vessel, s | 0 | 0.7 | 4.5 | 6.5 (used) | 10 | 16.45 |
|---|---|---|---|---|---|---|
| Loss, pcm | 191 | 199 | 227 | 236 | 248 | 261 |

An earlier version gave 205 pcm, close to the measurement. It held about twice the salt of the
loop data in the heads and left 0.7 s outside, so the agreement was partly an artefact.

## Assumptions

- Flow is axial in every column; in the heads it enters or leaves columns evenly over their
  height. The true flow pattern in the lower head is not modelled, and neither is the measured
  radial flow distribution.
- The salt volumes of the heads and of the whole circuit (1.905 m^3) are those of the loop data
  (`minor/data/loops/msre.toml`). What the model does not hold in the vessel, 0.49 m^3, counts as
  outside: the pipes, pump and heat exchanger (0.34 m^3) and the salt by which the modelled core
  and downcomer are smaller than in that data.
- Delayed fractions and decay constants are those of ORNL-TM-730, with the same spectrum for
  prompt and delayed neutrons.
- All fission energy is deposited where it is released (no separate gamma transport); 7 % goes
  to the graphite, which passes it to the salt with a conductance of 36 kW/K.
- Cross sections are linear in temperature and are accepted from 891 to 1031 K.
- The gap bypass follows from the geometry of the benchmark model; no measurement of it was used.
- OpenMC has not been rerun with the temperature field of the coupled solution.
