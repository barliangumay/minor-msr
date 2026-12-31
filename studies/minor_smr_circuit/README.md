# Heat exchanger, pump and pipes of MINOR-SMR, third round

`run.py` sizes 16200 circuits for 273 MW, drops those that break a limit and picks the one with the least fuel salt outside the core. `sensitivity.py` shows what the pick depends on. Limits and their sources are in `minor/data/minor_smr.toml`; the chosen sizes went into `minor/data/minor_smr_design.toml` as proposals.

```sh
PYTHONPATH=. uv run python studies/minor_smr_circuit/run.py          # writes results.toml, half a minute
PYTHONPATH=. uv run python studies/minor_smr_circuit/sensitivity.py  # writes sensitivity.toml, a minute
```

## Result

Two loops, each with one exchanger and one pump.

| Fuel salt outside the core | m³ |
|---|---|
| Tubes | 1.95 |
| Exchanger heads | 0.21 |
| Pipes | 2.00 |
| Pump bowls | 0.72 |
| Together | 4.88 |
| Assumed so far, scaled from the 2250 MW DMSR | 2.43 |

- 21 circuits keep all limits. The tube length of at most 9.144 m rejects 15112 of the 16200, the pressure drop of the coolant 13788.
- The coolant stands at both ends of its range on purpose: the cold end at the freezing margin, the hot end at the least that the efficiency of the MSDR needs.
- One, two or three loops need 4.88, 4.88 and 5.01 m³. Two were taken because half of the flow is left when one pump stops.

**The third round, 29 December 2026.** The pipes are no longer assumed by a rule of thumb (16.1 m a loop) but taken from the layout of `minor/design/layout.py`, 20.4 m, which was adopted. The same exchanger is chosen. The salt outside the core rises from 4.46 to 4.88 m³, so the burnup is calculated again. `results_round2.toml` and `sensitivity_round2.toml` keep the second round.

**What the first round missed.** It had no law for the edges of the baffles and multiplied the pressure drop of the tube bank by 3.5. It chose 1957 tubes with a pitch of 1.3 diameters and baffles 0.41 m apart, 4.09 m³ in all, and broke the limit on the coolant. The second round uses the law of Bell, unfitted, a factor of 1.2 from the MSBR exchanger, and baffles at most 0.285 m apart. All salt in the reactor grows by 1.7 % between the rounds, less than the 2 % from which the burnup has to be repeated.

**Flow in the tubes.** The Reynolds number is 5952 at the hot and 3525 at the cold end, below the 4000 where the turbulent law starts. No circuit within the limits is turbulent throughout; tubes of 9.75 m would be needed (`[tube_reynolds]`).

**Part load.** With both flows at half and the temperatures of full power a clean exchanger would need 1.77 times the built area. Half the power at full flow works (`[part_load]`).

## What it depends on

| Change | Fuel salt outside the core, m³ |
|---|---|
| Pipes half as long | 3.88 |
| Pipes one and a half times as long | 5.88 |
| No extra 15 % of area | 4.29 |
| Tubes up to 12 m | 4.54 |
| At most 4 m/s in the pipes | 5.76 |
| Coolant may leave at 800 K | 4.07 |
| Factor 1.0 instead of 1.2 on the pressure drop of the coolant | 4.73 |

The 15 % of area for errors of the method covers 25 % wrong conductivity of one salt or viscosity of the coolant (2 to 11 % more area each). It does not cover a fuel salt that is 25 % more viscous (20 %), nor a shell coefficient as wrong as in the MSRE check (29 %).

## Not in this study

Vessel, layout, stress, thermal expansion, corrosion, tritium and transients. Vibration enters only through the largest baffle spacing. The salt in reflector gaps and downcomer is not counted; it comes with the vessel in D2.
