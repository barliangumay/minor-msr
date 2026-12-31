# MSRE pump start-up and coastdown

The fuel pump of the Molten Salt Reactor Experiment was started and stopped at almost zero
power with U-235 fuel. A servo moved a control rod to hold the power, so the rod worth shows
the delayed neutron precursors that leave the core. Data and benchmark:
[Elhareef et al.](https://www.osti.gov/pages/servlets/purl/17010327), copied to
`minor/data/benchmarks/msre_pump.toml`.

`uv run python validation/msre_pump/run.py` runs the 1D loop (L1) and writes `results.toml`;
`run_rz.py` runs the precursors on the R-Z grid (L2) and writes `results_rz.toml`.

## Result

Mean absolute difference from the benchmark, in pcm. The target is the error reported by the
benchmark authors' own models.

| Case | Start-up | Coastdown |
| --- | --- | --- |
| Target | 11–21 | 5–13 |
| **MINOR L1 (200 cells)** | **47.0** | **21.8** |
| 100 cells | 46.1 | 21.5 |
| 400 cells | 47.1 | 21.8 |
| Half the time step | 47.0 | 21.8 |
| Benchmark's delayed neutron data | 34.7 | 12.4 |
| Flow zero after 20 s | not applicable | 17.4 |
| **MINOR R-Z (39 x 59 cells)** | **23.4** | **11.9** |
| Finer grid | 23.2 | 11.8 |
| Half the time step | 23.4 | 11.9 |

**With the R-Z model the coastdown meets the target and the start-up misses it by 2 pcm.** L1 meets
neither. Nothing was tuned to close the gap.

## The R-Z model

`minor/coupling/msre_pump.py` moves the precursors on the grid of the diffusion model, with flow in
the core channels, the heads and the downcomer, and weights each delayed neutron by the adjoint flux
where it is born. So both assumptions that made L1 lose too much are gone: the flux shape and the
worth of a precursor. It loses 224 pcm at full flow (L1 248, measured 205 to 212; the Serpent model
of the benchmark gives 222 ± 10).

What is left at start-up is timing. The flow in both cases is a calculated table, not a
measurement. If the flow came 1 s later than in the table the start-up error would be 18.8 pcm,
inside the target, but the coastdown 14.6 pcm, outside it. That is a test of sensitivity; the
results above use the table as it is.

## What the difference of L1 is

- The model loses 248 pcm of delayed neutrons at full flow. The measurement gives about
  205 to 212 pcm. For the coastdown this offset is almost the whole error.
- For the start-up it explains about half. The model also rises too early: it is 90 to
  120 pcm high from 5 to 10 s. The benchmark authors' own 1D model also rises a little too
  early, but it reaches 21 pcm for start-up and 4.6 pcm for coastdown, although it too has
  no bypass flow and no turbulent mixing. Those omissions therefore do not explain why
  MINOR is further off. The likelier causes are what differs: their model computes the
  neutron flux over core and plenums, while MINOR assumes the flux shape and the precursor
  worth.
- Cells and time step do not matter at this level: the error changes by less than 1 pcm.
- The delayed neutron data matter. With the adjoint weighted ENDF/B-VII.1 values that the
  benchmark uses, the full flow loss is 233 pcm and the coastdown error falls inside the
  range. The start-up error stays outside it.
- The flux shape is assumed: a sine in the core and a flat value in the downcomer and the
  plenums, with fission shares from ORNL-TM-730.
- A precursor is assumed to be worth as much as the fission density where it decays. A
  delayed neutron is born fast and the plenums have no graphite, so their fission density
  understates the worth there. The R-Z model, which computes both, halves the error.
- There is no mixing along the loop and no core bypass flow.

## Limits of the comparison

- The fuel flow was not measured. Table III of the benchmark is a calculation from the pump
  speed.
- The table ends at 20 s. The model holds the last value, 4 % of nominal flow. The last row
  above shows the other limit.
