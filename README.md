# MINOR

MINOR is a molten salt reactor (MSR) simulator for research and education. It couples neutronics with thermal hydraulics at four levels of detail:

| Level | Model |
|---|---|
| L0 | whole plant with one point per part: steady state and transients with feedback, decay heat and xenon |
| L1 | salt, precursors and temperature round the loop; flow from pump, friction and buoyancy |
| L2 | R-Z neutron diffusion with moving precursors, flow and heat |
| L3 | neutron diffusion in three dimensions |

It also has adapters for OpenMC and OpenFOAM, fuel depletion, uncertainty studies, a digital twin that follows sensor data, and a design search for the project's own concept, MINOR-SMR.

**MSRE validation:** the [natural period of oscillation](validation/msre_oscillation/README.md) from 0.075 to 7.5 MW agrees within 7 % rms. In the [pump tests](validation/msre_pump/README.md) the R-Z model meets the coastdown target and misses the start-up target by 2 pcm; the loop model meets neither. The peak power in [natural circulation](validation/msre_convection/README.md) is 18 % high. keff of the detailed OpenMC model is 2.7 % above the experiment and 0.6 % above the reference calculation.

**For research and education only.** Do not use it for licensing, safety decisions or control of a real reactor.

## Install and test

```sh
uv sync
uv run pytest
uv run ruff check .
```

## Run the MSRE case

```sh
uv run python -c 'from minor.steady import run_steady; print(run_steady("cases/msre_l0.toml").fields)'
```

The same reactor at level L1 is `cases/msre_loop.toml`.

For a transient, here a step of 100 pcm:

```sh
uv run python -c 'from minor.transient import run_transient; print(run_transient("cases/msre_l0.toml", 600, 0.05, lambda t: 1e-3)["power"][-1])'
```

## What is here

| Folder | Content |
|---|---|
| `minor` | the calculation: neutronics, thermal hydraulics, fuel depletion, design of MINOR-SMR, and its data with sources |
| `cases` | input files |
| `validation` | comparisons with experiments and other codes, with scripts and results |
| `studies` | calculations for MINOR-SMR, with scripts and results |
| `notebooks` | teaching notebooks |
| `tests` | tests |

Comments and result files mention the manual, the research papers and files in `docs/`. These are not part of this repository.

## Known issue

Until 31 December 2026 the geometry in `studies/minor_smr_integral/surroundings.py` had an error: the graphite of the reflector also covered the control rods and their guides. k of cases with rods or tubes could come out up to 3500 pcm too high. The code is corrected. These result files in `studies/minor_smr_integral/` were made before the correction and are being calculated again: `rods.toml`, `rods_keff.toml`, `start_up.toml`, `second_shutdown.toml`, the part `[rods]` of `surroundings.toml` and what `gaps.toml` takes from it. Cases without rods are not affected.

## Teaching notebooks

Start Jupyter from the repository root and open the `notebooks` folder. One notebook per phenomenon, in [notebooks/](notebooks): circulating precursors, temperature feedback, pump trip, heat sink, xenon, decay heat with fuel drain, and the 1D loop.

```sh
uv run --group notebooks jupyter lab
```

## Add a module

1. Write a class with `inputs`, `outputs`, `solve_steady` and `advance`.
2. Register it with `register(slot, name, cls)` from `minor.core.registry`.
3. Check it with `check_module_contract` from `minor.testing`.

Then name it in the `[modules]` table of a case file, as in `cases/`.

## Licence

[Apache-2.0](LICENSE). Data of others are listed in [NOTICE](NOTICE).
