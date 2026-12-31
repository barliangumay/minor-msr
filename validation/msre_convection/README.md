# MSRE natural circulation test

With U-233 fuel the fuel pump was stopped and the salt circulated by buoyancy. The operators
increased the cooling in steps and did not move the control rods, so the reactor power
followed the load through temperature feedback alone. Data: figure 1.16 of
[ORNL-4396](https://moltensalt.org/references/static/downloads/pdf/ORNL-4396.pdf), digitised
in `minor/data/benchmarks/msre_convection.toml`.

Run `uv run python validation/msre_convection/run.py` (a few minutes). Only the reactor inlet
temperature follows the measurement. It writes `results.toml`.

## Result

| Quantity | Measured | MINOR L1 |
| --- | --- | --- |
| Peak power | 354 kW | 417 kW |
| Final power (350 min) | 322 kW | 381 kW |
| Fuel flow at the peak | 31 gpm, about 4.4 kg/s (estimated in the report) | 4.7 kg/s |
| Mean power error | | 36 kW |
| Mean outlet temperature error | | 3.3 K |

**The level is about 18 % high.** Power rises after each cooling step, as in the test. Halving the
time step and the substeps changes the power by less than 1 kW. Nothing was tuned.

## Friction at low flow

An earlier version kept the friction coefficient of the pump design point at all flows and gave
528 kW at the peak and 6.3 kg/s. At 4 % of design flow the resistance is larger. The pump head is
now split over the parts of the loop with the pressure drops of ORNL-TM-728, and each part follows
its own law (`minor/data/loops/msre.toml`, `minor/thermal/friction.py`):

| Part | Head at design flow | Law |
| --- | --- | --- |
| Reactor vessel | 2.80 m | constant coefficient |
| Heat exchanger, tube bundle | 6.90 m | cross flow over a tube bank (Taborek), Reynolds number 5900 |
| Heat exchanger, nozzles and ends | 1.72 m | constant coefficient |
| Piping | 1.83 m | Blasius |

The viscosity of the salt at its own temperature enters too. The shares are design values, chosen
before the result was seen. Whatever they do not cover keeps a constant coefficient.

## What the remaining difference is

Temperature feedback fixes the temperature rise across the core, so the power is proportional to
the flow. The mean of inlet and outlet temperature falls by 6.7 K from start to peak in the test
and by 0.9 K in the model: about 90 pcm in the plant's reactivity balance are not in the model.
Three causes were switched on one at a time. The values are assumptions for a sensitivity study,
not fits (`CAUSES` in `run.py`, results in `results.toml`).

| Cause | Peak fission power, kW (measured 354) | Mean temperature fall, K (measured 6.7) |
| --- | --- | --- |
| none | 417 | 0.9 |
| afterheat 31 kW / 56 kW | 502 / 539 | 0.5 / 0.5 |
| graphite start -5 K, +16 K | 417, 417 | 0.9 |
| graphite start -16 K | the flow reverses: not modelled | |
| xenon of 0.1 MW equilibrium | 406 | 1.2 |
| xenon after 5 MW, test at once | 100 | 6.6 |
| xenon after 5 MW, 6 h / 12 h rest | 279 / 399 | 5.8 / 1.5 |
| xenon after 5 MW, 24 h / 72 h rest | 455 / 416 | -0.4 / 0.9 |
| xenon after 8 MW, test at once | 4 | the reactor stays subcritical |

- **Afterheat** raises the fission power, because the start temperature is higher and the rods
  hold the reactor there. It widens the gap. It does improve the start outlet temperature
  (908 K with 31 kW, 912.6 K measured).
- **Graphite start temperature** does not last: the graphite follows the salt in minutes, and the
  power after two hours is unchanged.
- **Xenon** is the only one of the three that can take up 90 pcm over hours. ORNL-4396 reports run
  17 at 8 MW for nine days from 28 January 1969 and then at 5 MW until the test of 12 February.
  The time at low power before the test was not found in the report. The result changes from
  21 % too low (6 h) to 29 % too high (24 h), so this time decides it.

**Conclusion: the target of 10 % is not met, and the error is narrowed to one named cause, the
xenon history, without proof.** A rest time between 6 and 12 h would give the measured peak;
picking it would be fitting, so no case replaces the base case. The xenon calculation uses U-235
yields and absorption data for U-233 fuel.

## Limits of the comparison

- The flow was not measured; 31 gpm is an estimate from the heat balance.
- The base case has no afterheat and no xenon.
- The digitised values carry about 3 kW and 0.6 K of reading uncertainty.
- Loop heights are from the INL SAM model of the MSRE.
