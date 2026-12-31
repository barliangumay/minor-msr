"""The wall of the vessel over 30 years and in a stop of the pumps. Writes vessel_wall.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/vessel_wall.py

About a minute. Targets K1 to K6 of docs/design/design-review.md. The wall beside the core, away from head, flange and nozzles.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import math  # noqa: E402
import tomllib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from old_salt import COOLANT_CUTBACK, PUMP_SHUTDOWN, salt_of  # noqa: E402

from minor.data.salt import load_salt  # noqa: E402
from minor.design import creep  # noqa: E402
from minor.design.integral import build, load_operation  # noqa: E402
from minor.design.integral_plant import integral_plant, integral_thermal  # noqa: E402
from minor.design.internals import metal_growth  # noqa: E402
from minor.design.smr import load_limits  # noqa: E402
from minor.thermal.heat_transfer import tube_nusselt  # noqa: E402

HERE = Path(__file__).parent
YEARS, STOPS = 30, 200
CAPACITY = 8860 * 580.0  # J/(m3 K), Hastelloy N near 840 K; the heat capacity is rounded
BORON_10 = 113.0  # atoms per million in the alloy with 0.01 % boron, gaps.toml
CAPTURE = 3837e-24 * math.sqrt(math.pi) / 2 * math.sqrt(293 / 839)  # cm2, boron-10 in a thermal flux at the temperature of the wall
# options of the plant, delay of the steam s, what is left of it, drive of the pumps, s until the rods begin to go in, drive of the coolant pumps
NEVER, RODS_IN, RODS = 1e9, 20.0, -0.025  # s for the rods to go in; what six of them hold with room for one stuck, gaps.toml
CASES = {"all_pumps": ({}, 10.0, 0.05, 0.0, NEVER), "all_pumps_fast_coast": ({"coast_time": 2.5}, 10.0, 0.05, 0.0, NEVER),
         "steam_lost": ({}, 0.0, 0.0, 1.0, NEVER), "steam_lost_rods_10_s": ({}, 0.0, 0.0, 1.0, 10.0), "steam_lost_rods_30_s": ({}, 0.0, 0.0, 1.0, 30.0),
         "coolant_lost_rods_30_s": ({}, COOLANT_CUTBACK, 0.05, 1.0, PUMP_SHUTDOWN, 0.0)}  # the last with the salt of year 30 and weak feedback


def returned(name: str) -> tuple[list[float], list[float]]:
    """Time, s, and temperature of the salt that comes to the wall, K."""
    options, delay, left, drive, rods, coolant = (*CASES[name], 1.0)[:6]
    thermal = integral_thermal(freezing=True, **options)
    plant = integral_plant(thermal, None if coolant else salt_of(30, True))
    first = thermal.fuel.cells["returns"][0] if not isinstance(thermal.fuel.cells["returns"], slice) else thermal.fuel.cells["returns"].start
    times, seen = [0.0], [float(plant.fields["fuel_temperature"].values[first])]
    while plant.time < 200:
        steam = 1 - (1 - left) * min(max(plant.time + 0.5 - delay, 0) / 30.0, 1)
        plant.step(0.5, inserted_reactivity=RODS * min(max(plant.time + 0.5 - rods, 0) / RODS_IN, 1), pump_drive=drive, coolant_drive=coolant, sink_fraction=steam)
        times.append(plant.time)
        seen.append(float(plant.fields["fuel_temperature"].values[first]))
    return times, seen


def main():
    module, limits = build(), load_operation()
    size, cold = module["size"], limits["inlet_temperature"]
    law, seconds = creep.creep_law(), YEARS * load_limits()["capacity_factor"] * 365.25 * 86400
    layer = next(c for c in tomllib.loads((HERE / "boron_layer.toml").read_text(encoding="utf-8"))["case"] if c["layer"] == size["layer"])
    flux = module["air"]["heat"] / (2 * math.pi * size["outer"] * 2 * size["end"] + math.pi * size["outer"] ** 2)
    expansion = (metal_growth(cold + 1) - metal_growth(cold - 1)) / 2
    # of the metal at one temperature, not the mean from room temperature on: the slope of twice the mean used there
    low, high = 5.7e-6 * 1.8, 9.5e-6 * 1.8
    expansion = max(expansion, low + (high - low) * (cold - 300) / 678)
    modulus, conductivity = 1e9 * creep.of_table("modulus", cold), creep.of_table("conductivity", cold)
    allowed = creep.allowable(cold)
    lines = ["# Written by vessel_wall.py. K, Pa, W, s. Strain and damage without unit.", "[metal]",
             *(f"{k} = {v:.5g}" for k, v in {"modulus": modulus, "conductivity": conductivity, "expansion": expansion, "allowable": allowed,
               "creep_power": law.power, "creep_heat_J_mol": law.heat, "creep_scatter_factor": math.exp(law.scatter),
               "rupture_scatter_factor": 10**law.rupture_scatter, "heat_flux_out": flux}.items())]
    # slower and faster alloy: two standard deviations of the tests
    weak = replace(law, rupture=(law.rupture[0] - 2 * law.rupture_scatter * cold, *law.rupture[1:]))
    worst = {}
    for wall in (size["wall"], 0.0508, 0.040):
        load = (module["pressure"] * size["inner"] / wall, module["checks"]["wall_stress"][0] * size["wall"] / wall)
        grid = creep.profile(cold, wall, flux, 1e6 * layer["vessel_heat_mean_W_cm3"], conductivity)
        first = float(creep.equivalent(*map(np.array, load)))
        for name, which, runs, faster in (("mean", law, STOPS, 1.0), ("weak", weak, STOPS, math.exp(2 * law.scatter)), ("no_stops", law, 1, 1.0)):
            life = creep.live(grid, load, modulus, expansion, which, seconds, runs, faster=faster)
            row = {"wall": wall, "drop_over_the_wall": grid[0] - grid[-1], "stress_load": first, **life}
            lines += ["[[life]]", f'alloy = "{name}"', *(f"{k} = {v:.4g}" for k, v in row.items())]
            if wall == size["wall"] and name == "weak":
                worst = row
    load = (module["pressure"] * size["inner"] / size["wall"], module["checks"]["wall_stress"][0])
    ring = module["flow"] / math.pi / (size["inner"] ** 2 - size["reflector"] ** 2)
    salt, wide = load_salt("msre_fuel"), 2 * (size["inner"] - size["reflector"])
    viscosity, conducts = salt.viscosity(cold), salt.conductivity(cold)
    # of the full flow; it falls with the flow, so the skin follows the salt more closely here than it will
    film = tube_nusselt(ring * wide / viscosity, viscosity * salt.heat_capacity(cold) / conducts) * conducts / wide
    lines += ["[film]", f"at_full_flow = {film:.4g}"]
    held = {}
    with ProcessPoolExecutor(4) as pool:
        for name, (times, seen) in zip(CASES, pool.map(returned, CASES), strict=True):
            shift = cold - seen[0]  # the plant model is a little warmer than the design
            lines += [f"[{name}]", f"salt_lowest = {min(seen) + shift:.4g}", f"salt_highest = {max(seen) + shift:.4g}"]
            # three times the mean of the allowable stress at the start and at the hottest
            limit = 1.5 * (allowed + creep.allowable(max(seen) + shift))
            lines.append(f"limit = {limit:.4g}")
            for wall in (size["wall"], 0.0508, 0.040):
                part = size["wall"] / wall
                grid = creep.profile(cold, wall, flux, 1e6 * layer["vessel_heat_mean_W_cm3"], conductivity)
                found = creep.shock(grid, lambda t, x=times, y=seen, s=shift: float(np.interp(t, x, y)) + s, film, wall, flux, conductivity,
                                    CAPACITY, modulus, expansion, (load[0] * part, load[1] * part), times[-1])
                lines += [f"{k}_{1e3 * wall:.0f}_mm = {v:.4g}" for k, v in found.items()]
                if wall == size["wall"]:
                    held[name] = found["range"] <= limit
    fluence = layer["vessel_thermal_flux"] * seconds
    helium = BORON_10 * (1 - math.exp(-CAPTURE * fluence))
    lines += ["[results]", f"helium_appm_thermal = {helium:.3g}",
              *(f"{k} = {str(bool(v)).lower()}" for k, v in {
                  "K1": worst["stress_load"] <= allowed, "K2": worst["stress_start"] <= 3 * allowed,
                  "K3": worst["creep_mean"] <= 0.01 and worst["creep_most"] <= 0.02, "K4": worst["damage"] <= 0.1,
                  "K5": held["all_pumps"] and held["all_pumps_fast_coast"], "K6": helium < 1,
                  **{f"{k}_held": held[k] for k in CASES if k.startswith(("steam", "coolant"))}}.items())]
    (HERE / "vessel_wall.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
