# TRANSFORM beside L1

[TRANSFORM](https://github.com/WyrdLab/TRANSFORM-Library) is a Modelica library, begun at Oak Ridge National Laboratory, for thermal hydraulic systems. `minor/adapters/transform.py` writes a plant of `minor.thermal.plant_1d` as a Modelica model of TRANSFORM parts. OpenModelica compiles and runs it in Docker, without network.

## Running

```bash
uv run python validation/transform/fetch.py                        # once: libraries and image, 1.1 GB, about a minute
PYTHONPATH=. uv run python validation/transform/msre.py            # MSRE, about half an hour
PYTHONPATH=. uv run python validation/transform/smr.py             # MINOR-SMR, about a quarter of an hour
PYTHONPATH=. uv run python validation/transform/closures.py        # laws of TRANSFORM put into L1, two friction runs, a minute
MEMORY=5g WORKERS=1 PYTHONPATH=. uv run python validation/transform/smr.py l1_base l1_fine l1_finest   # laws of L1 in TRANSFORM
MEMORY=4g PYTHONPATH=. uv run python validation/transform/msre.py both_loops_l1 both_loops_l1_fine
MEMORY=4g WORKERS=1 PYTHONPATH=. uv run python validation/transform/vessel.py   # MINOR-SMR in one vessel, six models, three quarters of an hour
```

Names of cases after the script run only those. `WORKERS` is the number of models at a time and `MEMORY` the limit of each. With twice the cells (`*_fine`) a model needs `MEMORY=4g`, with three times (`finest`) `MEMORY=5g`; run these with `WORKERS=1`.

## Files

| File | Content |
|---|---|
| `results_msre.toml` | steady state, both loops, pump tests, natural circulation |
| `results_smr.toml`, `curves_smr.npz` | MINOR-SMR at rest and in four transients |
| `results_vessel.toml` | the one-vessel plant with salt of 30 years: at rest and in three events |
| `results_closures.toml` | L1 with heat transfer laws of TRANSFORM, and with its friction changed |

The results are discussed in paper 6, section 3.3, those of the vessel in paper 8, section 3.5.7, and the method in chapter 22 of the manual. The margins were fixed in the plan before the first result.

## What to know before changing the adapter

- Only plants whose fuel loops are alike can be written: copies become `nParallel`. Others are refused.
- The library asks for pipes at least as long as they rise. Shorter ones are made longer, with volume and height kept.
- Wall friction is the library's. Losses with the law `pipe` are therefore left out of the text; a pressure drop listed as a constant although it holds wall friction would count twice.
- IDA is used with a dense matrix and at most second order. Natural circulation over hours needs `solver="sdirk2"`.
- `omc` must have ended before the C compiler starts, or the two together need more than 3 GB.
- The library's example `MSDR_noBOP` does not compile in OpenModelica 1.27.1. The parts used here do.
