"""Run the MSRE OpenMC model and write results.toml next to this file.

Needs OpenMC and OPENMC_CROSS_SECTIONS (ENDF/B-VII.1), see README.md.
"""

import math
import statistics
import tempfile
from pathlib import Path

import openmc

from minor.adapters.openmc_msre import build_model, load_spec

PARTICLES, BATCHES, INACTIVE = 40000, 150, 50
# OpenMC's own standard deviation ignores the correlation between batches, so every case is
# repeated and the uncertainty is taken from the spread between seeds.
SEEDS = (1, 2, 3, 4, 5)
STEP = 100.0  # K, temperature perturbation


def run(spec, seed, kinetics=False, **temperatures):
    model = build_model(spec, particles=PARTICLES, batches=BATCHES, inactive=INACTIVE, seed=seed,
                        **temperatures)
    if kinetics:
        model.add_kinetics_parameters_tallies(num_groups=6)
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
        model.run(cwd=folder, output=False)
    ) as result:
        keff = result.keff.nominal_value
        return keff, result.get_kinetics_parameters() if kinetics else None


def mean_and_error(values):
    """Mean and its standard error from independent repeats."""
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))


def main():
    spec = load_spec()
    hot = spec["temperature"] + STEP
    keff, fuel, graphite, generation, groups = [], [], [], [], []
    for seed in SEEDS:
        k0, kinetics = run(spec, seed, kinetics=True)
        k_fuel = run(spec, seed, fuel_temperature=hot)[0]
        k_graphite = run(spec, seed, graphite_temperature=hot)[0]
        keff.append(k0)
        fuel.append((1 / k0 - 1 / k_fuel) / STEP)
        graphite.append((1 / k0 - 1 / k_graphite) / STEP)
        generation.append(kinetics.generation_time.nominal_value)
        groups.append([b.nominal_value for b in kinetics.beta_effective])
        print(f"seed {seed}: keff {k0:.5f} fuel {fuel[-1]:.3g} graphite {graphite[-1]:.3g}",
              flush=True)

    def pair(values, digits=4):
        mean, error = mean_and_error(values)
        return f"[{mean:.{digits}g}, {error:.2g}]"

    by_group = [mean_and_error(values) for values in zip(*groups, strict=True)]
    lines = [
        "# Written by run.py. Each pair is [mean, standard error between seeds].",
        f'openmc_version = "{openmc.__version__}"',
        f"particles = {PARTICLES}\nbatches = {BATCHES}\ninactive = {INACTIVE}",
        f"seeds = {list(SEEDS)}",
        f"temperature_step_K = {STEP}",
        f"keff = {pair(keff, 6)}",
        f"generation_time_s = {pair(generation)}",
        f"beta_effective = {pair([sum(g) for g in groups])}",
        "beta_groups = [" + ", ".join(f"{m:.4g}" for m, _ in by_group) + "]",
        "beta_groups_std = [" + ", ".join(f"{e:.2g}" for _, e in by_group) + "]",
        f"fuel_temperature_coefficient_per_K = {pair(fuel)}",
        f"graphite_temperature_coefficient_per_K = {pair(graphite)}",
        f"isothermal_temperature_coefficient_per_K = "
        f"{pair([f + g for f, g in zip(fuel, graphite, strict=True)])}",
    ]
    (Path(__file__).parent / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
