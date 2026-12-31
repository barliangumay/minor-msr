"""Temperature coefficients of the detailed MSRE model over five seeds.

Needs OpenMC and OPENMC_CROSS_SECTIONS, see README.md. About 25 minutes on 10 cores.
Writes results_coefficients_detailed.toml.
"""

import math
import statistics
import tempfile
from pathlib import Path

import openmc

from minor.adapters.openmc_msre import build_model, load_spec

PARTICLES, BATCHES, INACTIVE = 40000, 150, 50
SEEDS = (1, 2, 3, 4, 5)
STEP = 100.0  # K


def keff(spec, seed, **temperatures) -> float:
    model = build_model(spec, particles=PARTICLES, batches=BATCHES, inactive=INACTIVE, seed=seed,
                        detailed=True, **temperatures)
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
        model.run(cwd=folder, output=False)
    ) as result:
        return result.keff.nominal_value


def pair(values) -> str:
    error = statistics.stdev(values) / math.sqrt(len(values))
    return f"[{statistics.fmean(values):.5g}, {error:.2g}]"


def main():
    spec = load_spec()
    hot = spec["temperature"] + STEP
    base, fuel, graphite = [], [], []
    for seed in SEEDS:
        k0 = keff(spec, seed)
        base.append(k0)
        fuel.append((1 / k0 - 1 / keff(spec, seed, fuel_temperature=hot)) / STEP)
        graphite.append((1 / k0 - 1 / keff(spec, seed, graphite_temperature=hot)) / STEP)
        print(f"seed {seed}: keff {k0:.5f} fuel {fuel[-1]:.3g} graphite {graphite[-1]:.3g}",
              flush=True)
    total = [f + g for f, g in zip(fuel, graphite, strict=True)]
    text = (
        "# Written by coefficients_detailed.py: [mean, standard error between seeds]\n"
        f"seeds = {list(SEEDS)}\nkeff = {pair(base)}\n"
        f"fuel_temperature_coefficient_per_K = {pair(fuel)}\n"
        f"graphite_temperature_coefficient_per_K = {pair(graphite)}\n"
        f"isothermal_coefficient_per_K = {pair(total)}\n"
    )
    (Path(__file__).parent / "results_coefficients_detailed.toml").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
