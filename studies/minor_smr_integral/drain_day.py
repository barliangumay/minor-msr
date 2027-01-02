"""How long the fuel stays liquid without power, when all that cools it is better than expected. Writes drain_day.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/drain_day.py

Targets F1 to F4: docs/design/design-review.md, forty-fourth round. Model and draws: week.py.
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import week

DAYS = 5.0  # of each run; 7 in the results stands for fuel that is liquid all that time
TARGET = 3.0  # days, fixed before the runs; the fuel is drained before day 2
ONE = {"films_twice_as_good": {"films": 2.0}, "heat_10_percent_lower": {"hotter": 0.9}, "fine_cells": {"cells": 2.0}}
CASES = {"expected": {}} | ONE | {"all_at_once": {k: v for job in ONE.values() for k, v in job.items()}}
SPREAD = {"draws": {}, "draws_films_twice_as_good": {"films": 2.0}}
LOOPS = {"one_loop": 1, "two_loops": 2}


def frozen(job: dict) -> float:
    job = job | {"days": DAYS, "until_frozen": True}
    for finer in (1.0, 2.0, 4.0):  # shorter steps where the flow did not converge
        try:
            return week.run(job | {"finer": finer})["fuel_freezes_d"]
        except RuntimeError as error:
            print(f"steps {finer:g} times as short: {error}", job, flush=True)
    raise RuntimeError("the flow does not converge")


def main():
    week.running()
    drawn = week.draws()
    named = {(loop, name): job | {"loops": n} for loop, n in LOOPS.items() for name, job in CASES.items()}
    spread = {(loop, name): [job | {"loops": n, "by": by} for by in drawn] for loop, n in LOOPS.items() for name, job in SPREAD.items()}
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "6")), mp_context=multiprocessing.get_context("fork")) as pool:
        first = {key: pool.submit(frozen, job) for key, job in named.items()}
        rows = {key: pool.map(frozen, jobs, chunksize=2) for key, jobs in spread.items()}
        first = {key: job.result() for key, job in first.items()}
        rows = {key: np.array(list(found)) for key, found in rows.items()}
    lines = [f"# Written by drain_day.py. Days until the first fuel is under its liquidus, runs of {DAYS:g} days; 7: not in that time."]
    for loop in LOOPS:
        lines += [f"\n[{loop}]", *(f"{name} = {day:.4g}" for (where, name), day in first.items() if where == loop)]
        for (where, name), days in rows.items():
            if where == loop:
                lines += [f"\n[{loop}.{name}]", f"runs = {len(days)}", f"earliest = {days.min():.4g}", f"middle = {np.median(days):.4g}",
                          f"under_3_days = {int((days < TARGET).sum())}", f"days = [{', '.join(f'{d:.4g}' for d in days)}]"]
    (week.HERE / "drain_day.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
