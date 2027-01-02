"""Stress in the vessel wall while the reactor follows the load. Writes load_wall.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/load_wall.py      four minutes on two processes

The worst runs of load_following.py again, salt of year 30 with weak feedback, now with the salt at the wall kept over time.
Then the wall as in vessel_wall.py. For F4 of docs/design/design-review.md, twenty-first round.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import math  # noqa: E402
import tomllib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from load_following import HOLD, LOW, REST, STEP, open_heat, steam  # noqa: E402
from old_salt import salt_of  # noqa: E402
from vessel_wall import CAPACITY  # noqa: E402

from minor.data.salt import load_salt  # noqa: E402
from minor.design import creep  # noqa: E402
from minor.design.integral import build, load_operation  # noqa: E402
from minor.design.integral_plant import integral_plant, integral_thermal  # noqa: E402
from minor.thermal.heat_transfer import tube_nusselt  # noqa: E402

HERE = Path(__file__).parent


def at_the_wall(speed: float) -> tuple[list[float], list[float]]:
    thermal = integral_thermal(freezing=True)
    plant = integral_plant(thermal, salt_of(30, 1))
    back, way, whole = thermal.fuel.cells["returns"].start, 100 * (1 - LOW) / speed * 60, open_heat(thermal, plant)
    times, seen = [0.0], [float(plant.fields["fuel_temperature"].values[back])]
    while plant.time < 2 * way + HOLD + REST - 1e-6:
        share = steam(plant.time + STEP, way) * whole / open_heat(thermal, plant)
        plant.step(STEP, sink_fraction=share, pump_drive=1.0, coolant_drive=1.0, inserted_reactivity=0.0)
        times.append(plant.time)
        seen.append(float(plant.fields["fuel_temperature"].values[back]))
    return times, seen


def main():
    module, cold = build(), load_operation()["inlet_temperature"]
    size, metal = module["size"], tomllib.loads((HERE / "vessel_wall.toml").read_text(encoding="utf-8"))["metal"]
    layer = next(c for c in tomllib.loads((HERE / "boron_layer.toml").read_text(encoding="utf-8"))["case"] if c["layer"] == size["layer"])
    wall, salt, wide = size["wall"], load_salt("msre_fuel"), 2 * (size["inner"] - size["reflector"])
    load = (module["foot_pressure"] * size["inner"] / wall, module["checks"]["wall_stress"][0])
    ring = module["flow"] / math.pi / (size["inner"] ** 2 - size["reflector"] ** 2)
    viscosity, conducts = salt.viscosity(cold), salt.conductivity(cold)
    film = tube_nusselt(ring * wide / viscosity, viscosity * salt.heat_capacity(cold) / conducts) * conducts / wide
    grid = creep.profile(cold, wall, metal["heat_flux_out"], 1e6 * layer["vessel_heat_mean_W_cm3"], metal["conductivity"])
    lines = ["# Written by load_wall.py. K, Pa, s. limit: three times the mean of the allowable stress at the coldest and at the hottest."]
    with ProcessPoolExecutor(2) as pool:
        for speed, (times, seen) in zip((5.0, 10.0), pool.map(at_the_wall, (5.0, 10.0)), strict=True):
            shift = cold - seen[0]
            found = creep.shock(grid, lambda t, x=times, y=seen, s=shift: float(np.interp(t, x, y)) + s, film, wall, metal["heat_flux_out"], metal["conductivity"],
                                CAPACITY, metal["modulus"], metal["expansion"], load, times[-1], 2.0)
            steepest = max(abs(b - a) for a, b in zip(seen, seen[30:], strict=False)) / 30 / STEP
            lines += [f"\n[per_cent_a_minute_{speed:g}]", f"salt_lowest = {min(seen) + shift:.5g}", f"salt_highest = {max(seen) + shift:.5g}", f"steepest_K_per_s = {steepest:.3g}",
                      f"limit = {1.5 * (creep.allowable(cold) + creep.allowable(max(seen) + shift)):.4g}", *(f"{k} = {v:.4g}" for k, v in found.items())]
    (HERE / "load_wall.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
