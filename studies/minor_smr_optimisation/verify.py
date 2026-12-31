"""The three picked designs in OpenMC, five seeds each. Writes verified.toml.

    PYTHONPATH=. python studies/minor_smr_optimisation/verify.py

Needs OpenMC and OPENMC_CROSS_SECTIONS, see validation/msre_openmc/README.md.
"""

import statistics
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sample import THREADS, TOGETHER, run_core

from minor.design.smr import assess, load_limits, target_keff

HERE = Path(__file__).parent
results = "results.toml"  # where the designs are read from
SEEDS = (101, 102, 103, 104, 105)  # none of these was used for the fits
SIZE = {"particles": 10000, "batches": 90, "inactive": 30}
NAMES = ("salt_fraction", "diameter", "pitch", "enrichment")


def main():
    designs = tomllib.loads((HERE / results).read_text(encoding="utf-8"))["design"]
    jobs = [(name, seed) for name in designs for seed in SEEDS]
    with ProcessPoolExecutor(TOGETHER) as pool:
        rows = list(pool.map(
            run_core, [{n: designs[name][n] for n in NAMES} for name, _ in jobs],
            [seed for _, seed in jobs], [SIZE] * len(jobs), [THREADS] * len(jobs),
        ))
    lines = [
        "# Written by verify.py. [mean, standard error] over five seeds; units as in results.toml.",
        f"target_keff = {target_keff(load_limits()):.4f}",
    ]
    for name, design in designs.items():
        mine = [r for (n, _), r in zip(jobs, rows, strict=True) if n == name]
        lines.append(f"\n[{name}]")
        for key in ("keff", "salt_coefficient", "total_coefficient", "power_peak", "fast_flux"):
            values = [r[key] for r in mine]
            error = statistics.stdev(values) / len(values) ** 0.5
            lines.append(f"{key} = [{statistics.fmean(values):.5g}, {error:.2g}]")
        core = {k: statistics.fmean(r[k] for r in mine)
                for k in ("power_peak", "power_radial", "fast_flux")}
        out = assess({n: design[n] for n in NAMES}, core)
        lines += [f"{k} = {float(out[k]):.4g}" for k in ("graphite_life", "graphite_temperature")]
        lines.append(f"fitted_graphite_life = {design['graphite_life']}")
    (HERE / "verified.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
