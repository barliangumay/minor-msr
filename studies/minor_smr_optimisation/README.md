# MINOR-SMR optimisation

Three cores for the 273 MW (100 MWe) MINOR-SMR, picked from 282 285 candidates and checked in OpenMC. Numbers are in `results.toml` (search) and `verified.toml` (check). They are predictions of a concept. Do not size a real core or fuel load with them. The full account, with failed attempts, is research paper 5, section 3.1.

**A first set of cores (212, 297 and 473 cm) is withdrawn.** Only their strongest channel had been checked. In channels of about 40 % of that power the flow is laminar and graphite would reach 1230 to 1260 K, far above the limit of 1023 K.

## Result

| | Compact | Balanced | Long life |
|---|---|---|---|
| Diameter and height, cm | 308 | 378 | 464 |
| Salt fraction | 0.354 | 0.235 | 0.131 |
| Lattice pitch, cm | 1.52 | 1.99 | 2.59 |
| Channel diameter, cm | 1.02 | 1.09 | 1.06 |
| Graphite between channels, cm | 0.50 | 0.90 | 1.53 |
| Enrichment, % U-235 | 7.1 | 6.1 | 6.3 |
| Core volume, m³ | 23.0 | 42.6 | 78.7 |
| Power density, MW/m³ | 11.9 | 6.4 | 3.5 |
| U-235 in core and loop, kg | 90 | 94 | 106 |
| Graphite life, years | 11.7 | 18.4 | 29.8 |
| Hottest graphite, K (limit 1023) | 1022 | 1022 | 1022 |
| Total temperature coefficient, 1e-5/K | -8.6 ± 0.5 | -9.3 ± 0.5 | -10.5 ± 0.4 |
| Salt temperature coefficient, 1e-5/K | -5.4 ± 0.2 | -4.8 ± 0.3 | -4.9 ± 0.4 |
| keff (aim 1.0504) | 1.0523 ± 0.0007 | 1.0518 ± 0.0005 | 1.0504 ± 0.0004 |

The last five rows are the OpenMC check, five new seeds per core with their standard error. keff is within 0.002 of the aim, graphite life within 0.8 % and graphite temperature within 1 K of the search. Both temperature coefficients are negative by more than 11 standard errors.

The cores have **no margin on temperature**. With salt that conducts 25 % worse, within what is known of it, graphite would reach 1039 to 1040 K, or the power would have to fall to 76 %.

- **Compact** is the smallest core that meets all limits. Temperature sets its size; its graphite lasts longer than the four years asked.
- **Long life** needs the least U-235 of all cores whose graphite lasts the 30 years of the plant.
- **Balanced** is the point of the front closest to the best core volume, U-235 and life at once, on logarithmic scales. Another weighting gives another core.

A graphite life of 20 and 30 years needs at least 43 and 67.5 m3. The table `[[life]]` in `results.toml` has the steps between.

## Method

1. `sample.py first 72` runs OpenMC for 72 cores spread over salt fraction 0.06 to 0.30, diameter 200 to 600 cm, pitch 4 to 16 cm and enrichment 1.5 to 19.75 %. Every core is run cold, with hot salt, and with hot salt and graphite (+200 K). `sample.py narrow 24` adds lattices with a pitch of 1.5 to 4 cm and salt fractions up to 0.40, `sample.py tight 20` a pitch of 1.1 to 1.8 cm and salt fractions up to 0.60.
2. `run.py` fits keff, both coefficients, the power peaks and the fast flux with kriging. The error is measured on cores left out of the fit: 0.27 % for keff, about 3 % for peaks and flux, 2.3e-5 and 2.7e-5 per K for the coefficients.
3. For each salt fraction, diameter and pitch of a grid it finds the lowest enrichment that is critical, then the temperatures, life and masses (`minor/design/smr.py`), and drops what breaks a limit. Temperatures are checked in all channels from the strongest down to a quarter of its power, along the whole height, with a model for flow that is still developing (`minor/design/channel.py`).
4. `sample.py near 12` and, at the end, `sample.py last 8` add cores near the best ones, and `run.py` is repeated each time.
5. `verify.py` runs the three picks with five seeds that were not used before.

Core height equals the diameter, with a 50 cm graphite reflector. The fuel is the MSRE carrier salt. Salt flow follows the radial power, as with orifices. Salt temperatures are those of the MSDR, 838.7 and 949.8 K.

```sh
PYTHONPATH=. python studies/minor_smr_optimisation/sample.py first 72   # OpenMC, about 70 min on 10 cores
PYTHONPATH=. python studies/minor_smr_optimisation/sample.py narrow 24
PYTHONPATH=. python studies/minor_smr_optimisation/sample.py near 12
PYTHONPATH=. python studies/minor_smr_optimisation/sample.py tight 20
PYTHONPATH=. python studies/minor_smr_optimisation/sample.py last 8
PYTHONPATH=. uv run python studies/minor_smr_optimisation/run.py        # about a minute
PYTHONPATH=. python studies/minor_smr_optimisation/verify.py
```

OpenMC and its data are set up as in `validation/msre_openmc/README.md`.

## Limits used

All values and sources are in `minor/data/minor_smr.toml`.

| Limit | Value | Source | Share of critical designs that meet it |
|---|---|---|---|
| Graphite temperature | 1023 K | ORNL/TM-7207 | 18 % |
| Channel diameter | 1.016 cm or more | the MSRE channel, ORNL-TM-728 | 72 % |
| Graphite life | 4 years at 3e22 n/cm2 above 50 keV | ORNL-4541 | 94 % |
| Salt velocity | 2.59 m/s | ORNL-4541 | 96 % |
| Salt fraction | 0.37 or less | ORNL-4541, zone II, the most salt in any graphite zone of the cited designs | by the search range |
| Both temperature coefficients below zero by 2 standard deviations | | this project | more than 99 % |
| Enrichment | 19.75 % | below 20 % | by the search range |

Together, 3.9 % of the designs meet all of them. Two more limits hold for every design because the salt temperatures are fixed: the inlet is 132 K above the liquidus of the salt (707 K), and the outlet is 28 K below the 978 K at which the MSBR design runs the same metal, Hastelloy N.

The aim for keff is 1.0504: our detailed OpenMC model of the MSRE lies 0.0274 above experiment, xenon takes 0.0105, and 0.0125 is set aside for rods, metal, samarium and precursors lost to the loop. The last value is a choice of this project.

## What drives the design

Graphite temperature decides. Fission heat made in the salt warms the slow layer at the channel wall, by an amount that goes with the heat per volume of salt and the square of the channel diameter. Together these go with the square of the lattice pitch and not with the salt fraction, so a cool core needs a narrow lattice. The smallest channel and the largest salt fraction allowed set the smallest pitch, 1.48 cm, and the compact core sits close to it. Without the limit on salt fraction the search runs to 1.5 mm of graphite between the channels, which nobody could build.

`[[sensitivity]]` repeats the search with one value changed. Core volumes are for compact, balanced and long life.

| Change | Core volume, m3 | U-235, kg |
|---|---|---|
| none | 23.0 / 42.6 / 78.7 | 90 / 94 / 106 |
| Salt conductivity 25 % lower | 31.3 / 49.6 / 78.7 | 109 / 110 / 115 |
| Salt conductivity 25 % higher | 18.3 / 39.4 / 81.8 | 79 / 82 / 103 |
| Graphite conductivity 30 % lower | 23.0 / 42.6 / 78.7 | 90 / 94 / 106 |
| Channels at least 1.27 cm | 35.1 / 51.6 / 75.7 | 121 / 120 / 122 |
| Fluence limit 25 % lower | 23.0 / 49.6 / 111.2 | 90 / 95 / 125 |
| Graphite limit 25 K lower | 39.4 / 55.7 / 78.7 | 127 / 125 / 127 |
| Salt fraction up to 0.5 | 15.7 / 36.5 / 78.7 | 110 / 96 / 107 |
| Salt outlet 25 K lower | 12.9 / 32.5 / 81.8 | 67 / 72 / 102 |
| Reserve in keff 0.05 higher | 23.0 / 42.6 / 75.7 | 105 / 103 / 116 |

The outlet temperature is a strong lever. It is not a variable here because the efficiency is fixed, so the search would always take the coldest outlet.

## What it leaves out

**Fuel burnup is the largest gap.** These are fresh cores. The plant uses about 92 kg of U-235 a year at a capacity factor of 0.75, as much as the compact core holds. Fuel must be added all the time:

- Topping up with 19.75 % uranium means about 470 kg of uranium a year, added to the 1260 to 1680 kg in these cores. Neither the changed salt nor the solubility of the uranium is assessed.
- Fission products other than xenon and samarium get no reserve. In the ORNL/TM-7207 reactor they take 5.6 % of the neutrons. The case with +0.05 shows the size of that effect.
- The specific power is 2.6 to 3.0 MW per kg of U-235. The design of ORNL/TM-7207 has 0.65, that of ORNL-4541 1.5. A real plant would carry more fissile material than these cores do.

Also not in it: cost, stress in graphite and vessel, change of graphite dimensions and conductivity under irradiation, clogging and tolerances of narrow channels, control rods, afterheat, accidents, proliferation. The salt conductivity is a substitute value, known to about 25 %. Whether the keff bias of the MSRE holds for these cores is not known.
