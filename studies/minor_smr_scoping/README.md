# MINOR-SMR neutronics scoping

A first look at how salt fraction, enrichment and core size change the neutronics of MINOR-SMR. Numbers are in `results.toml`. Use them to compare designs, not to size a core or a fuel load.

## Method

Model: `minor/adapters/openmc_smr.py`, OpenMC 0.16.0, ENDF/B-VII.1.

- Fuel: the MSRE carrier salt (LiF-BeF2-ZrF4-UF4) with uranium enriched up to 19.75 %. The thorium salt of the MSDR is left for later because its density has no source in this repository yet.
- Lattice: square graphite block, pitch 5.08339 cm, one round salt channel. The salt volume fraction sets the channel radius.
- `[[cell]]`: infinite lattice. k-infinity and temperature coefficients from a +100 K step, mean and standard error of three seeds.
- `[[core]]`: cylinder with height equal to diameter and a 50 cm graphite reflector. One seed per case. No vessel, control rods, piping, depletion or xenon.
- Power density: 273 MW thermal (100 MWe at the 36.6 % efficiency of the MSDR, ORNL-TM-3832).

Run it as described in `validation/msre_openmc/README.md`, with `python studies/minor_smr_scoping/run.py`.

## Infinite lattice

k-infinity, and in brackets the isothermal temperature coefficient in 1e-5/K.

| Salt fraction | 5 % U-235 | 10 % U-235 | 19.75 % U-235 |
|---|---|---|---|
| 0.10 | 1.022 (-8.0 ± 0.9) | 1.336 (-4.4 ± 1.1) | 1.578 (-2.5 ± 0.3) |
| 0.15 | 1.089 (-5.6 ± 1.6) | 1.378 (-3.2 ± 0.4) | 1.588 (-2.7 ± 0.7) |
| 0.225 | 1.114 (-4.7 ± 0.7) | 1.375 (-3.0 ± 0.8) | 1.559 (-1.9 ± 0.3) |
| 0.30 | 1.103 (-3.9 ± 0.5) | 1.344 (-1.9 ± 1.2) | 1.510 (-1.6 ± 0.0) |
| 0.40 | 1.065 (-4.7 ± 0.9) | 1.285 (-2.9 ± 1.0) | 1.437 (-1.4 ± 0.4) |

The last digit of the errors is rough, since three seeds give only a rough spread.

## Finite core

keff, single runs (OpenMC standard deviation about 0.001, which understates the real one).

| Diameter and height, cm | Power density, MW/m3 | 10 %, f=0.15 | 10 %, f=0.225 | 19.75 %, f=0.15 | 19.75 %, f=0.225 |
|---|---|---|---|---|---|
| 200 | 43.4 | 1.035 | 1.090 | 1.285 | 1.309 |
| 300 | 12.9 | 1.181 | 1.215 | 1.418 | 1.419 |
| 400 | 5.4 | 1.251 | 1.272 | 1.478 | 1.468 |
| 500 | 2.8 | 1.287 | 1.302 | 1.513 | 1.495 |

## What the results say

- Every mean temperature coefficient is negative. The graphite part is within two standard errors of zero in three cases: 5 % at f=0.40, 10 % at f=0.30 and 19.75 % at f=0.40.
- On the whole, and within the errors, lower enrichment and less salt give a stronger negative coefficient.
- k-infinity peaks at a salt fraction of 0.15 to 0.225.
- At 10 % enrichment, cores of 300 cm and larger have far more reactivity than a critical core needs, before xenon, burnup and losses are counted. A lower enrichment is worth studying next.

Working point for the first coupled model: salt fraction 0.15, 10 % U-235, 300 cm core. It is a starting point, not an optimum.

## Limits

- The same modelling approach overpredicts keff of the MSRE by 4.5 % against experiment and 2.3 % against the reference calculation (`validation/msre_openmc/README.md`). Whether that bias carries over to this design is not known.
- Temperature coefficients are for the infinite lattice, so leakage is not included.
- Material temperature limits, freezing, graphite lifetime and safety are not assessed.
