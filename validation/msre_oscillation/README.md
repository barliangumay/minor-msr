# Natural period of oscillation of the MSRE

After a small disturbance the power of the MSRE oscillates slowly, because the temperature feedback
acts through the heat stored in salt and graphite. The period is long at low power and short at high
power. ORNL measured it from transients and from the peak of the frequency response:
[ORNL-TM-1647](https://moltensalt.org/references/static/downloads/pdf/ORNL-TM-1647.pdf), figure 29,
digitised in `minor/data/benchmarks/msre_oscillation.toml`.

Run `PYTHONPATH=. uv run python validation/msre_oscillation/run.py` (about 10 minutes; `WORKERS` sets the number of processes). It puts a
pulse of 1 pcm into the L1 loop model at steady state and takes the peak in the spectrum of the
power. It writes `results.toml`.

## Result

| Power | Measured | L1, coolant temperature fixed | Ratio | L1 with the coolant loop | Ratio |
| --- | --- | --- | --- | --- | --- |
| 0.075 MW | 28.8 min | 24.8 min | 0.86 | 29.6 min | 1.03 |
| 0.465 MW | 10.7 min | 10.0 min | 0.93 | 12.1 min | 1.13 |
| 1.0 MW | 7.0 min | 6.7 min | 0.96 | 8.1 min | 1.16 |
| 2.5 MW | 4.2 min | 3.9 min | 0.93 | 4.7 min | 1.10 |
| 5.0 MW | 2.4 min | 2.4 min | 1.00 | 2.6 min | 1.11 |
| 6.8 MW | 1.8 min | 1.9 min | 1.03 | 2.0 min | 1.10 |
| 7.5 MW | 1.7 min | 1.7 min | 1.03 | 1.9 min | 1.09 |

The root mean square difference is 7 % over a hundredfold range of power, and 11 % with the coolant
loop. The loop repairs the lowest power and makes the other periods too long
(paper 6, section 4.3.6). Nothing was fitted. Half
the time step changes the period by less than 1 %.

This checks what a steady state cannot: feedback coefficients, heat capacities, heat transfer to the
graphite and delayed neutrons together.

## Limits

- The points were read from a scanned figure with logarithmic axes, to a few per cent.
- Only the period is compared. ORNL's measured amplitude of the response carried an unexplained
  factor that differed from test to test, so it is no reference.
- Without the coolant loop the coolant salt has a fixed temperature, and a weaker heat sink stands
  for low power. With it the radiator is made weaker instead, and the exchanger keeps its strength.
- How ORNL set the radiator in each test is not known; pipe lengths of the coolant loop are derived.
- Decay heat and xenon are left out. ORNL's own predicted curve gives about 22 min at 0.1 MW.
