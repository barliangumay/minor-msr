"""keff of the detailed MSRE model over five seeds. Writes results_detailed.toml.

Needs OpenMC and OPENMC_CROSS_SECTIONS, see README.md. About 8 minutes on 10 cores.
"""

import math
import statistics
import tempfile
from pathlib import Path

import openmc

from minor.adapters.openmc_msre import build_model, load_spec

SEEDS = (1, 2, 3, 4, 5)


def run(seed: int) -> float:
    model = build_model(load_spec(), particles=20000, batches=130, inactive=40, seed=seed,
                        detailed=True)
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
        model.run(cwd=folder, output=False)
    ) as result:
        return result.keff.nominal_value


def main():
    values = []
    for seed in SEEDS:
        values.append(run(seed))
        print(seed, values[-1], flush=True)
    error = statistics.stdev(values) / math.sqrt(len(values))
    text = (
        "# Written by detailed.py: [mean, standard error between seeds]\n"
        f"seeds = {list(SEEDS)}\nkeff = [{statistics.fmean(values):.5f}, {error:.2g}]\n"
    )
    (Path(__file__).parent / "results_detailed.toml").write_text(text)


if __name__ == "__main__":
    main()
