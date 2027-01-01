"""Temperature coefficients of the purged cores with more neutrons. Writes coefficients.toml.

    PYTHONPATH=. python studies/minor_smr_burnup/coefficients.py [core] [year:seed ...]

Every run is kept as a [[run]]; the [[case]] tables are means over all runs of a core and year.
Without arguments the runs of PLAN that are missing are made; with the name of a core only for that one.

run.py knows each coefficient to 1e-5 1/K only, too coarse once the one of the salt comes near
zero. Here the salts that run.py kept in work/ are run again with new seeds, each with three times
the histories. Needs the environment of run.py.
"""

import os
import pickle
import statistics
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
CASES = ("compact_purge20", "balanced_purge10", "long_life_purge10", "long_life_purge10_circuit",
         "long_life_purge10_vessel2", "long_life_purge5_vessel3", "long_life_purge10_vessel3")
AT_EVERY_AGE = ("long_life_purge5_vessel3", "long_life_purge10_vessel3")
PLAN = {5.5: (201, 202, 203), 16.5: (201, 202, 203, 204, 205, 206), 30: (201, 202, 203)}
PLAN_NOW = PLAN | {0: (201, 202, 203), 1: (201, 202, 203)}
SIZE = {"particles": 15000, "batches": 90, "inactive": 30}
TOGETHER, THREADS = 3, 3
NAMES = ("salt_fraction", "diameter", "pitch", "enrichment")


def one(case: str, year: float, seed: int) -> dict:
    from minor.adapters.openmc_burnup import coefficients
    from minor.adapters.openmc_msre import load_spec
    from minor.design.smr import assess, load_limits

    designs = tomllib.loads((HERE / "cores.toml").read_text(encoding="utf-8"))["design"]
    core = {n: designs[case.split("_purge")[0]][n] for n in NAMES}
    rows, runs = pickle.loads((HERE / "work" / f"{case}.pickle").read_bytes())
    run = runs[[r["year"] for r in rows].index(year)]
    limits = load_limits()
    if case.endswith(("_circuit", "_vessel2", "_vessel3")):
        made = tomllib.loads((HERE / f"{case}.toml").read_text(encoding="utf-8"))["design"]
        limits = limits | {"loop_volume": made["salt_outside"]}
    volume = float(assess(core, rows[0], limits)["salt_volume"])
    return coefficients(load_spec(), core, run["salt"], volume, run["rates"], seed=seed,
                        threads=THREADS, **SIZE)


def write(runs: list[dict]):
    lines = ["# Written by coefficients.py. 1/K, [mean, standard error from the neutron statistics];",
             "# spread: standard error from the scatter of the seeds."]
    for case in CASES:
        for year in sorted({r["year"] for r in runs}):
            mine = [r for r in runs if r["core"] == case and r["year"] == year]
            if len(mine) < 2:
                continue
            lines += ["\n[[case]]", f'core = "{case}"', f"year = {year}", f"seeds = {len(mine)}"]
            for name in ("salt_coefficient", "total_coefficient", *(("cold_keff",) if all("cold_keff" in r for r in mine) else ())):
                values = [r[name] for r in mine]
                error = sum(r[f"{name}_sigma"] ** 2 for r in mine) ** 0.5 / len(mine)
                spread = statistics.stdev(values) / len(values) ** 0.5
                lines += [f"{name} = [{statistics.fmean(values):.{5 if name == 'cold_keff' else 4}g}, {error:.2g}]",
                          f"{name}_spread = {spread:.2g}"]
    for run in runs:
        lines += ["\n[[run]]", f'core = "{run["core"]}"', f"year = {run['year']}",
                  f"seed = {run['seed']}",
                  *(f"{n} = {v:.{6 if 'keff' in n else 4}g}" for n, v in run.items() if "coefficient" in n or "keff" in n)]
    (HERE / "coefficients.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
    path = HERE / "coefficients.toml"
    runs = tomllib.loads(path.read_text(encoding="utf-8")).get("run", []) if path.exists() else []
    done = {(r["core"], r["year"], r["seed"]) for r in runs}
    given = sys.argv[1:]
    cases = [given.pop(0)] if given and given[0] in CASES else CASES
    wanted = [(float(y), int(s)) for y, s in (a.split(":") for a in given)] or [
        (year, seed) for year, seeds in PLAN_NOW.items() for seed in seeds]
    given = len(sys.argv) > 2
    jobs = [(c, y, s) for y, s in wanted for c in cases if (c, y, s) not in done and (given or c in AT_EVERY_AGE or y in PLAN)]
    with ProcessPoolExecutor(TOGETHER) as pool:
        for (case, year, seed), row in zip(jobs, pool.map(one, *zip(*jobs, strict=True)) if jobs
                                           else [], strict=True):
            runs.append({"core": case, "year": year, "seed": seed, **row})
            print(case, year, seed, *(f"{n} {v:.3g}" for n, v in row.items()), flush=True)
            write(runs)
    write(runs)


if __name__ == "__main__":
    main()
