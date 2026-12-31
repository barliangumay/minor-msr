"""OpenMC runs of many MINOR-SMR cores. Appends to samples.toml and skips what is in it.

    PYTHONPATH=. python studies/minor_smr_optimisation/sample.py first 72
    PYTHONPATH=. python studies/minor_smr_optimisation/sample.py narrow 24
    PYTHONPATH=. python studies/minor_smr_optimisation/sample.py near 12
    PYTHONPATH=. python studies/minor_smr_optimisation/sample.py tight 20
    PYTHONPATH=. python studies/minor_smr_optimisation/sample.py last 8

`first` covers a wide range. `narrow` covers the fine lattices with laminar channels, the only ones
that keep the graphite cool. `near` adds cores around the front that run.py finds from those. That
front ended at the smallest pitch sampled, so `tight` goes below it with more salt, and `last` adds
cores around the front found from all others.

Needs OpenMC and OPENMC_CROSS_SECTIONS, see validation/msre_openmc/README.md. Each core is run
three times: at 911 K, with hot salt, and with hot salt and graphite.
"""

import math
import os
import sys
import tempfile
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from minor.uq.sampling import latin_hypercube

HERE = Path(__file__).parent
SAMPLES = HERE / "samples.toml"
RANGES = {  # enrichment on a logarithmic scale
    "salt_fraction": (0.06, 0.30), "diameter": (200.0, 600.0), "pitch": (4.0, 16.0),
    "log_enrichment": (math.log(0.015), math.log(0.1975)),
}
NARROW = {
    "salt_fraction": (0.06, 0.40), "diameter": (250.0, 600.0), "pitch": (1.5, 4.0),
    "log_enrichment": (math.log(0.03), math.log(0.15)),
}
TIGHT = {
    "salt_fraction": (0.30, 0.60), "diameter": (220.0, 450.0), "pitch": (1.1, 1.8),
    "log_enrichment": (math.log(0.04), math.log(0.16)),
}
STEP = 200.0  # K
TOGETHER, THREADS = 3, 3
SIZE = {"particles": 5000, "batches": 80, "inactive": 30}


def run_core(design: dict, seed: int, size: dict = SIZE, threads: int = THREADS) -> dict:
    """keff, both temperature coefficients (1/K) and the profiles of one core."""
    import openmc

    from minor.adapters.openmc_msre import load_spec
    from minor.adapters.openmc_smr import core_model, core_profiles, enriched, with_pitch

    spec = with_pitch(enriched(load_spec(), design["enrichment"]), design["pitch"])
    hot = spec["temperature"] + STEP
    keff, profiles = [], {}
    for case in ({}, {"fuel_temperature": hot}, {"fuel_temperature": hot, "graphite_temperature": hot}):
        model = core_model(
            spec, design["salt_fraction"], design["diameter"], seed=seed, profiles=not case,
            **size, **case,
        )
        with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
            model.run(cwd=folder, output=False, threads=threads)
        ) as result:
            keff.append((result.keff.nominal_value, result.keff.std_dev))
            if not case:
                profiles = core_profiles(result, design["diameter"])
    rho = [-1 / k for k, _ in keff]
    noise = [s / k**2 for k, s in keff]
    return {
        "keff": keff[0][0], "keff_sigma": keff[0][1],
        "salt_coefficient": (rho[1] - rho[0]) / STEP,
        "salt_coefficient_sigma": math.hypot(noise[0], noise[1]) / STEP,
        "total_coefficient": (rho[2] - rho[0]) / STEP,
        "total_coefficient_sigma": math.hypot(noise[0], noise[2]) / STEP,
        **profiles,
    }


def load_samples() -> list[dict]:
    if not SAMPLES.exists():
        return []
    return tomllib.loads(SAMPLES.read_text(encoding="utf-8")).get("core", [])


def run_all(designs: list[dict], stage: str):
    done = {(c["stage"], c["number"]) for c in load_samples()}
    left = [(i, d) for i, d in enumerate(designs) if (stage, i) not in done]
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
    with ProcessPoolExecutor(TOGETHER) as pool, open(SAMPLES, "a", encoding="utf-8") as out:
        if not done:
            out.write("# Written by sample.py. Lengths in cm, coefficients in 1/K.\n")
        jobs = {pool.submit(run_core, d, i + 1): (i, d) for i, d in left}
        for job in as_completed(jobs):
            number, design = jobs[job]
            row = design | job.result()
            out.write(f'\n[[core]]\nstage = "{stage}"\nnumber = {number}\n')
            out.writelines(f"{name} = {value:.6g}\n" for name, value in row.items())
            out.flush()
            print(stage, number, f"keff {row['keff']:.4f}", flush=True)


def spread(ranges: dict, count: int, seed: int) -> list[dict]:
    drawn = latin_hypercube(ranges, count, seed=seed)
    return [
        {"salt_fraction": float(f), "diameter": float(d), "pitch": float(p),
         "enrichment": math.exp(e)}
        for f, d, p, e in zip(*drawn.values(), strict=True)
    ]


def first(count: int) -> list[dict]:
    return spread(RANGES, count, 1)


def narrow(count: int) -> list[dict]:
    return spread(NARROW, count, 3)


def tight(count: int) -> list[dict]:
    return spread(TIGHT, count, 5)


def near(count: int) -> list[dict]:
    return around(count, ("first", "narrow"), 2)


def last(count: int) -> list[dict]:
    return around(count, ("first", "narrow", "near", "tight"), 6)


def around(count: int, stages: tuple, seed: int) -> list[dict]:
    """Cores of the front of the samples of these stages, evenly over its volumes, moved a little."""
    import numpy as np
    from run import NAMES, Neutronics, front_of, search

    from minor.design.smr import load_limits

    fits = Neutronics([c for c in load_samples() if c["stage"] in stages])
    designs, masks = search(fits, load_limits())
    good = np.logical_and.reduce(list(masks.values()))
    designs = {n: v[good] for n, v in designs.items()}
    front = np.flatnonzero(front_of(designs))
    order = front[np.argsort(designs["core_volume"][front], kind="stable")]
    picked = order[np.linspace(0, len(order) - 1, count).round().astype(int)]
    generator = np.random.default_rng(seed)
    moved = {n: designs[n][picked] * generator.uniform(0.92, 1.08, count) for n in NAMES}
    moved = {n: np.clip(v, *fits.range[n]) for n, v in moved.items()}
    return [{n: float(v[i]) for n, v in moved.items()} for i in range(count)]


def main():
    stage, count = sys.argv[1], int(sys.argv[2])
    stages = {f.__name__: f for f in (first, narrow, near, tight, last)}
    run_all(stages[stage](count), stage)


if __name__ == "__main__":
    main()
