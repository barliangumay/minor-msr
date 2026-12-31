# MINOR-SMR when pumps stop

`run.py` calculates the plant of `minor/design/plant.py` (two fuel loops, two coolant loops, point kinetics) for 15 minutes after each of 25 events. `kinetics.py` gives the generation time and the delayed neutrons of the core.

```sh
PYTHONPATH=. uv run python studies/minor_smr_plant/run.py   # writes results.toml and curves.npz, five minutes on eight cores (WORKERS=8)
PYTHONPATH=. python studies/minor_smr_plant/kinetics.py     # writes kinetics.toml, needs OpenMC and studies/minor_smr_burnup/work, an hour
```

Naming cases calculates only those and writes both files with them alone.

## Result

- Both fuel pumps stop, no scram: the power falls from 273 to 41 MW in two minutes; the salt reaches 1064 K within 15 minutes.
- With the steam generators left alone, the fuel salt reaches its freezing point (707 K) after 67 s, with a scram after 63.5 s. Cutting the heat transfer to 5 % within 30 s avoids it if it begins at most 40 s after the pumps stop with a coastdown of 10 s. With the faster coastdown of published studies (1.7 to 6.8 s) 40 s is too late and 20 s still works; 20 s is the requirement since 29 December 2026.
- Coolant pumps stop: the coolant reaches its freezing point (658 K) after 28.5 s.
- The pipes are those of the layout, 20.4 m a loop (third round of D1). `results_round2.toml` and `curves_round2.npz` keep the run with 16.1 m, on which paper 6, section 3.2, rests.
- With the latent heat counted (`freezing.py`, writes `freezing.toml`) the first salt reaches its freezing point at the same moments. At 900 s, still rising, the hottest fuel after both pumps stop is 1081 K instead of 1064 K; followed to 1800 s the maxima are 1165 and 1155 K. A frozen pipe does not block in the model.
- One of two fuel pumps stops: 150 MW remain, and 4 % of the design flow of its loop runs backwards.

The results of `run.py` are calculated without freezing, with a fixed steam temperature. Layout, coolant pipes and coastdown time are assumed. Details: paper 6, section 3.2, manual chapter 21.
