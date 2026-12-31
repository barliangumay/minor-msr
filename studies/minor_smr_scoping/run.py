"""MINOR-SMR neutronics scoping. Writes results.toml next to this file.

Needs OpenMC and OPENMC_CROSS_SECTIONS (ENDF/B-VII.1), see validation/msre_openmc/README.md.
"""

import math
import statistics
import tempfile
from pathlib import Path

import openmc

from minor.adapters.openmc_msre import load_spec
from minor.adapters.openmc_smr import cell_model, core_model, enriched

SALT_FRACTIONS = (0.10, 0.15, 0.225, 0.30, 0.40)
ENRICHMENTS = (0.05, 0.10, 0.1975)
CORE_DIAMETERS = (200.0, 300.0, 400.0, 500.0)  # cm, height equal to diameter
CORE_FRACTIONS = (0.15, 0.225)
SEEDS = (1, 2, 3)  # one run understates its uncertainty, see validation/msre_openmc
STEP = 100.0  # K
THERMAL_POWER = 273e6  # W: 100 MWe at the 36.6 % efficiency of the MSDR (ORNL-TM-3832)
OUTPUT = Path(__file__).parent / "results.toml"


def keff(model):
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
        model.run(cwd=folder, output=False)
    ) as result:
        return result.keff.nominal_value, result.keff.std_dev


def mean_and_error(values):
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))


def cell_point(spec, fraction):
    """k-infinity and the two temperature coefficients, each as (mean, standard error)."""
    hot = spec["temperature"] + STEP
    base, fuel, graphite = [], [], []
    for seed in SEEDS:
        k0 = keff(cell_model(spec, fraction, seed=seed))[0]
        k_fuel = keff(cell_model(spec, fraction, fuel_temperature=hot, seed=seed))[0]
        k_graphite = keff(cell_model(spec, fraction, graphite_temperature=hot, seed=seed))[0]
        base.append(k0)
        fuel.append((1 / k0 - 1 / k_fuel) / STEP)
        graphite.append((1 / k0 - 1 / k_graphite) / STEP)
    total = [f + g for f, g in zip(fuel, graphite, strict=True)]
    return [mean_and_error(values) for values in (base, fuel, graphite, total)]


def pair(value):
    return f"[{value[0]:.5g}, {value[1]:.2g}]"


def main():
    base = load_spec()
    with open(OUTPUT, "w", encoding="utf-8") as out:

        def write(text):
            out.write(text + "\n")
            out.flush()
            print(text, flush=True)

        write("# Written by run.py. Each pair is [mean, standard error].")
        write(f'openmc_version = "{openmc.__version__}"')
        write(f"seeds = {list(SEEDS)}\ntemperature_step_K = {STEP}")
        write(f"thermal_power_W = {THERMAL_POWER:.6g}")
        for enrichment in ENRICHMENTS:
            spec = enriched(base, enrichment)
            for fraction in SALT_FRACTIONS:
                k_inf, fuel, graphite, total = cell_point(spec, fraction)
                write(
                    f"\n[[cell]]\nenrichment = {enrichment}\nsalt_fraction = {fraction}\n"
                    f"k_inf = {pair(k_inf)}\nfuel_coefficient_per_K = {pair(fuel)}\n"
                    f"graphite_coefficient_per_K = {pair(graphite)}\n"
                    f"isothermal_coefficient_per_K = {pair(total)}"
                )
        for enrichment in ENRICHMENTS[1:]:
            spec = enriched(base, enrichment)
            for fraction in CORE_FRACTIONS:
                for diameter in CORE_DIAMETERS:
                    k = keff(core_model(spec, fraction, diameter))
                    volume = math.pi * (diameter / 200) ** 2 * diameter / 100  # m^3
                    write(
                        f"\n[[core]]\nenrichment = {enrichment}\nsalt_fraction = {fraction}\n"
                        f"diameter_cm = {diameter}\nkeff = {pair(k)}\n"
                        f"power_density_MW_per_m3 = {THERMAL_POWER / volume / 1e6:.3g}\n"
                        f"salt_volume_core_m3 = {fraction * volume:.3g}"
                    )


if __name__ == "__main__":
    main()
