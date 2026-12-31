"""Reduced model of the coupled MSRE over power and pump flow. Writes results_reduced.toml.

    PYTHONPATH=. uv run python validation/uncertainty/reduced_model.py
"""

import time
from itertools import product
from pathlib import Path

import numpy as np

from minor.coupling.msre import solve_msre_coupled
from minor.uq.reduced import ReducedModel
from minor.uq.sampling import latin_hypercube

HERE = Path(__file__).parent
RANGES = {"power": (1e6, 1e7), "flow": (0.5, 1.0)}  # W, fraction of the design flow
TRAIN, TEST = 40, 15
FIELDS = ("power", "salt_temperature", "graphite_temperature", "delayed_source")


def points(samples: int, seed: int) -> list:
    s = latin_hypercube(RANGES, samples, seed)
    return [{n: float(v[i]) for n, v in s.items()} for i in range(samples)]


def corners() -> list:
    return [dict(zip(RANGES, values, strict=True)) for values in product(*RANGES.values())]


def full(point: dict) -> dict:
    core = solve_msre_coupled(39, 59, power=point["power"], flow_fraction=point["flow"])
    return {name: getattr(core, name) for name in FIELDS}


def main():
    train = points(TRAIN, seed=1) + corners()  # the model accepts the whole box
    start = time.perf_counter()
    snapshots = [full(p) for p in train]
    full_time = (time.perf_counter() - start) / len(train)
    models = {
        name: ReducedModel(RANGES, train, np.array([s[name] for s in snapshots]), energy=1e-8)
        for name in FIELDS
    }
    # inside, and the middle of every edge: the errors are largest at the boundary
    edges = [{**c, name: sum(RANGES[name]) / 2} for c in corners() for name in RANGES]
    test = points(TEST, seed=2) + edges
    exact = [full(p) for p in test]
    start = time.perf_counter()
    reduced = [{name: m(p) for name, m in models.items()} for p in test]
    fast_time = (time.perf_counter() - start) / TEST
    lines = [
        "# Written by reduced_model.py. error: largest difference of any cell at any test point,",
        "# relative to the largest value of the field.",
        f"train = {len(train)}\ntest = {len(test)}",
        f"full_model_seconds = {full_time:.3g}",
        f"reduced_model_seconds = {fast_time:.2g}",
    ]
    for name, model in models.items():
        error = max(
            np.abs(r[name] - e[name]).max() / np.abs(e[name]).max()
            for r, e in zip(reduced, exact, strict=True)
        )
        lines += [f"\n[{name}]", f"modes = {model.modes}", f"error = {error:.2e}"]
    (HERE / "results_reduced.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
