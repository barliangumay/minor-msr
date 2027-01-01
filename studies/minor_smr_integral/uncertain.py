"""Spread of the transients when all uncertain data are drawn anew. Writes uncertain.toml, with --ages uncertain_ages.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/uncertain.py       half an hour on WORKERS processes, four if not set
    ... --ages                                                                         the other four ages, and a blocked module at all five: six times as long

Sizes of the design stay; salt, films, losses, pumps and kinetics change, and each plant first finds its own steady state at
full power. Draws are independent, so the largest of 59 bounds 95 % of all outcomes with a confidence of 95 % (Wilks).
Targets E1 to E4: docs/design/design-review.md, thirty-first round; A1 to A4 for the other ages: thirty-fifth round.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import old_salt  # noqa: E402

from minor.components.network import Network  # noqa: E402
from minor.design import integral_plant as plant  # noqa: E402
from minor.design.reference import load_design  # noqa: E402
from minor.species.decay_heat import DecayHeat  # noqa: E402
from minor.thermal.plant_1d import PlantLoops  # noqa: E402
from minor.uq.sampling import regression_coefficients  # noqa: E402

YEAR, RUNS, SEED = 30, 59, 31
CASES = ("fuel_pumps_stop_rods", "one_fuel_pump_stops", "feed_of_a_quarter_day", "coolant_stops_steam_cut_5_s_rods", "steam_half_more", "steam_lost_rods")
BLOCKED = ("module_blocked_fuel", "module_blocked_coolant")
RANGE = {"fuel_conductivity": 0.25, "fuel_density": 0.01, "fuel_heat_capacity": 0.05, "fuel_viscosity": 0.10,
         "coolant_density": 0.05, "coolant_heat_capacity": 0.02, "coolant_conductivity": 0.15, "coolant_viscosity": 0.10,
         "heat_transfer": 0.15, "fuel_losses": 0.15, "coolant_losses": 0.15, "coast_time": 0.30, "delayed_neutrons": 0.05, "decay_heat": 0.10, "feed_worth": 0.10}
ERRORS = ("salt_coefficient", "total_coefficient")  # drawn in standard errors, from -2 to 2
HIGH, LOW = ("fuel_high", "graphite_high", "wall_high"), ("fuel_low", "coolant_low")


def drawn() -> dict[str, np.ndarray]:
    dice = np.random.default_rng(SEED)
    return {n: 1 + dice.uniform(-r, r, RUNS) for n, r in RANGE.items()} | {n: dice.uniform(-2, 2, RUNS) for n in ERRORS}


def other(salt, name: str, by: dict):
    """The salt with each property multiplied by its draw. An arrhenius or linear law keeps its shape."""
    laws = {}
    for key, law in salt.correlations.items():
        factor = by.get(f"{name}_{key}", 1.0)
        a, *rest = law.coefficients
        laws[key] = replace(law, coefficients=(a * factor, *((b * factor for b in rest) if law.form == "linear" else rest)))
    return replace(salt, correlations=laws)


def one(job: tuple[str, dict, float]) -> dict:
    name, by, age = job

    class Heat(DecayHeat):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            self.fraction = self.fraction * by["decay_heat"]

    def loops(fuel, core, coolant, joints, **options):
        networks = []
        for network, kind in ((fuel, "fuel"), (coolant, "coolant")):
            new = Network(network.pipes, other(network.salt, kind, by), plant_middle[kind])
            new.loss_drop = new.loss_drop * by[f"{kind}_losses"]
            networks.append(new)
        joints = [replace(j, exchanger=replace(j.exchanger, correction=by["heat_transfer"])) for j in joints]
        return PlantLoops(networks[0], core, networks[1], joints, **options)

    def kinetics(year, weak, coarse=False):
        middle, weaker = salt_of(year, False, False), salt_of(year, True, False)
        both = [(k["salt_coefficient"], k["salt_coefficient"] + k["graphite_coefficient"]) for k in (middle, weaker)]
        salt, total = (m + (w - m) / 2 * by[n] for m, w, n in zip(*both, ERRORS, strict=True))
        return middle | {"salt_coefficient": salt, "graphite_coefficient": total - salt, "delayed_fractions": tuple(b * by["delayed_neutrons"] for b in middle["delayed_fractions"])}

    limits, loop = plant.load_operation(), load_design()["coolant"]
    plant_middle = {"fuel": (limits["inlet_temperature"] + limits["outlet_temperature"]) / 2, "coolant": (loop["cold_temperature"] + loop["hot_temperature"]) / 2}
    salt_of, thermal, worth = old_salt.salt_of, old_salt.integral_thermal, old_salt.feed_worth
    kept = plant.PlantLoops, plant.DecayHeat
    try:
        plant.PlantLoops, plant.DecayHeat = loops, Heat
        old_salt.salt_of, old_salt.feed_worth = kinetics, lambda year: worth(year) * by["feed_worth"]
        old_salt.integral_thermal = lambda **options: thermal(coast_time=load_design()["pump"]["coast_time"] * by["coast_time"], **options)
        return old_salt.one((name, age, False, old_salt.STEP), False)
    finally:
        plant.PlantLoops, plant.DecayHeat = kept
        old_salt.salt_of, old_salt.integral_thermal, old_salt.feed_worth = salt_of, thermal, worth


def main():
    ages = "--ages" in sys.argv
    sets = [(name, year) for year in old_salt.AGES for name in (*(CASES if year != YEAR else ()), *BLOCKED)] if ages else [(name, YEAR) for name in CASES]
    draws = drawn()
    still = {n: 1.0 for n in RANGE} | {n: 0.0 for n in ERRORS}
    jobs = [(name, still, year) for name, year in sets] + [(name, {k: float(v[i]) for k, v in draws.items()}, year) for name, year in sets for i in range(RUNS)]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "4"))) as pool:
        found = []
        for row in pool.map(one, jobs):
            found.append(row)
            if len(found) % 20 == 0:
                print(len(found), "of", len(jobs), flush=True)
    lines = ["# Written by uncertain.py. K. nominal: no data changed; bound: largest (_high) or least (_low) of 59 runs; middle: their median."]
    for n, (name, year) in enumerate(sets):
        rows = found[len(sets) + n * RUNS:len(sets) + (n + 1) * RUNS]
        lines += [f'\n[{name}."{year:g}"]' if ages else f"\n[{name}]", f"runs = {len(rows)}", f"ran_away = {sum('runs_away_at' in r for r in rows)}"]
        for key in HIGH + LOW:
            values = np.array([r[key] for r in rows])
            lines.append(f"{key} = {{ nominal = {found[n][key]:.5g}, middle = {np.median(values):.5g}, bound = {values.max() if key in HIGH else values.min():.5g} }}")
        for key in ("fuel_high", "coolant_low"):
            values = np.array([r[key] for r in rows])
            if values.std() < 0.05:
                continue
            shares, fit = regression_coefficients(draws, values)
            most = sorted(shares, key=lambda k: -abs(shares[k]))[:5]
            lines += [f"fit_{key} = {fit:.3g}", f"shares_{key} = {{ {', '.join(f'{k} = {shares[k]:.2g}' for k in most)} }}"]
    (HERE / f"uncertain{'_ages' if ages else ''}.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
