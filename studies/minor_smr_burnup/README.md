# MINOR-SMR burnup

Three 273 MW (100 MWe) cores of MINOR-SMR with a margin on graphite temperature, followed for 30 years with uranium added on line. The full account, with failed attempts, is research paper 5, section 3.2. The numbers are predictions of a concept. Do not size a real core or fuel load with them.

## Result

With feed of 19.75 % enriched uranium alone the compact core ends between 3 and 4 years and the balanced one between 7.5 and 10. The long-life one runs for 30 years with nine times its first uranium, but ends with keff 0.014 below its aim. U-238 piles up until more feed no longer raises keff (`worth.toml`). If part of the salt is replaced by fresh carrier every year, all three run for 30 years:

| | Compact | Balanced | Long life |
|---|---|---|---|
| Diameter and height, cm | 355 | 403 | 459 |
| Salt fraction | 0.354 | 0.270 | 0.188 |
| Lattice pitch, cm | 1.53 | 1.80 | 2.12 |
| First enrichment, % U-235 | 6.7 | 6.0 | 5.8 |
| Core volume, m³ | 35.1 | 51.6 | 75.7 |
| Salt replaced, % a year | 20 | 10 | 10 |
| Uranium fed, kg a year | 530 | 454 | 420 |
| Uranium in the salt, first and last, kg | 1761, 1997 | 1975, 3358 | 2086, 3043 |
| Highest share of trifluorides, mol % (limit 0.75) | 0.11 | 0.17 | 0.15 |
| Hottest graphite with 19 K margin, K (limit 1023.15) | 1023.6 | 1023.2 | 1023.1 |
| Graphite lasts, years | 18.5 | 23.0 | 29.1 |
| Salt temperature coefficient after 5.5 to 30 years, 1e-5/K (fresh -4.5 to -5.0) | -1.2 to -1.5 | -1.5 to -1.8 | -1.8 to -2.0 |

The salt coefficient, the fast feedback, falls to about a third of its fresh value and stays negative by at least 3.3 standard errors. Paper 5, section 3.2, recommends the long-life core: least uranium, least U-235 in the discarded salt, and graphite for nearly 30 years. No transient has been calculated yet.

The table assumes 2.43 m³ of salt outside core and plenums. The files with `circuit` in their names use 4.09 m³, the first round of the sized circuit. With it the long-life core with 10 % purge needs 424 kg of uranium a year and still runs for 30 years; with feed only it ends with keff 0.021 below its aim. The third round, with the pipes of the layout, holds 4.88 m³ and was burnt again (files `*_circuit3.toml`, `--circuit --tag 3`): with 10 % purge the long-life core is critical for 30 years on 427 kg of uranium a year and ends 25 pcm above its aim (346 pcm rms over the steps); the uranium in the salt goes from 2342 to 3139 kg. With feed only it ends with keff 0.010 below its aim. The gap between the two feed-only rounds (0.021 and 0.010) is mostly the noise of one run at the last step. The one-vessel layout holds 5.09 m³ (`long_life_purge10_vessel.toml`, `--vessel`): 428 kg a year, 272 pcm above the aim after 30 years. With the gap at the wall as downcomer it holds 5.92 m³, at an outlet of 939.8 K (`long_life_purge10_vessel2.toml`, `--vessel --tag 2`): 430 kg a year, 81 pcm above the aim. `run.py --circuit` refuses to continue a file made with another volume.

The design in use has one vessel with 6.43 m³ of salt outside the core and lithium with 0.001 % lithium-6. Its run is `long_life_purge5_vessel3.toml`, with 5 % of the salt replaced a year: 126 kg of uranium-235 at the start, 400 kg of uranium a year, critical for all 30 years. `purge.py` compares it with five other rates (paper 8, section 3.6).

## Files

| Script | Writes | What it does | Time |
|---|---|---|---|
| `cores.py` | `cores.toml` | search of `../minor_smr_optimisation` again, with a margin on graphite temperature | a minute |
| `run.py [--purge 0.1] [--circuit \| --vessel] [--tag 3] [core ...]` | one file per core and purge | 30 years in 17 steps, one OpenMC run each; `--circuit` takes the salt outside the core from the design file (files `*_circuit.toml`) | hours |
| `purge.py` | `purge.toml` | six purge rates of the design in use compared by uranium, discarded salt, limits and cost; needs their runs and one with `--seed 1` | a second |
| `worth.py compact 2.2` | `worth.toml` | keff in OpenMC after feed is added at once | minutes |
| `check.py` | `check.toml` | first 2.2 years of the compact core with OpenMC's own depletion | about an hour |
| `stop.py` | `stop.toml` | how long feed alone still holds keff after the last run | a minute |
| `scheme.py` | `scheme.toml` | what the time steps alone do to the salt of `check.py` | a few minutes |
| `same_salt.py` | `same_salt.toml` | keff of both salts of `check.py` with the same new seeds | hours |
| `verify.py` | `verified.toml` | five seeds of the three fresh cores | half an hour |
| `coefficients.py` | `coefficients.toml` | temperature coefficients of the purged cores with more neutrons | hours |

All scripts but `cores.py`, `run.py` and `verify.py` need the folder `work/` that `run.py` leaves behind. It is not in the repository. Set up OpenMC and its data as in `validation/msre_openmc/README.md`, the chain as in `validation/depletion/README.md`, and start the scripts from the repository root with `PYTHONPATH=.`.

OpenMC 0.16.0 can lose the feed to rounding. `check.py` therefore brings its own scaled solver; [the note on the fault](../openmc_rounding/README.md) has the details.

## Not in it

Purge rates between 0 and 5 %, transients, afterheat, xenon in the graphite, changed properties of the burnt salt, storage of the discarded salt, safeguards, cost.
