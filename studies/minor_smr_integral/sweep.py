"""Which coil, gas gap, cooler and drain tank meet the limits of the layout in one vessel? Writes sweep.toml.

    uv run python studies/minor_smr_integral/sweep.py

About a minute. Only one part changes at a time; the others keep the values of the data file.
"""

import copy
import itertools
import math
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from minor.data.salt import SaltRangeWarning, load_salt
from minor.design.drain import cool_down
from minor.design.integral import afterheat, drain_tubes, load_choices, size_coil, work_out
from minor.design.smr import load_limits

HERE = Path(__file__).parent


def changed(**parts) -> dict:
    choices = copy.deepcopy(load_choices())
    for name, value in parts.items():
        part, key = name.split("__")
        choices[part][key] = value
    return choices


def coil(case) -> dict:
    speed, columns, ratio = case
    limits = load_limits()
    found, duty = size_coil(changed(exchanger__tube_speed=speed, exchanger__columns=columns, exchanger__across_ratio=ratio), limits)
    fits = duty["tube_drop"] <= limits["tube_drop_limit"] and duty["shell_drop"] * limits["coolant_drop_factor"] <= limits["coolant_drop_limit"]
    return {"speed": speed, "columns": columns, "ratio": ratio, "tubes": found.tubes, "length": found.length, "height": found.height,
            "shell": found.shell, "salt": found.tube_volume, "tube_drop": duty["tube_drop"], "reynolds": duty["least_reynolds"], "fits": fits}


def air(case) -> dict:
    gap, fins, emissivity = case
    warnings.simplefilter("ignore", SaltRangeWarning)
    found = work_out(changed(air__gap=gap, guard__fins=fins, air__emissivity=emissivity))
    return {"gap": gap, "fins": fins, "emissivity": emissivity, "graphite_peak": found["loss"]["peak"], "heat_in_operation": found["air"]["heat"],
            "fits": found["loss"]["peak"] <= load_limits()["graphite_temperature_limit"]}


def cooler(case) -> dict:
    channels, height, stack, number = case
    warnings.simplefilter("ignore", SaltRangeWarning)
    found = work_out(changed(cooler__channels=channels, cooler__height=height, air__stack=stack, air__stacks=number))
    peaks = {"graphite_peak": found["loss"]["peak"], "tank_peak": found["drained"]["peak"], "gas_cold": found["air"]["inlet"]}
    return {"channels": channels, "height": height, "stack": stack, "coolers": number} | peaks | {
        "fits": all(found["checks"][k][0] <= found["checks"][k][1] for k in ("graphite_without_power", "tank_temperature", "concrete_warm"))}


def tank(case) -> dict:
    outer, depth, count = case
    warnings.simplefilter("ignore", SaltRangeWarning)
    choices, limits, salt = changed(tank__tube_outer=outer, tank__depth=depth, tank__tubes=count), load_limits(), load_salt("msre_fuel")
    choices["tank"]["damper_leak"] = 1.0  # the sweep is older than the dampers
    tubes, volume = drain_tubes(choices, 28.3), 22.6  # height of the coolers over the middle of the tank
    found = cool_down(tubes, salt, volume * salt.density(894.0), limits["outlet_temperature"],
                      lambda t: afterheat(t, limits["thermal_power"]), choices["tank"]["start"], days=0.5)
    return {"outer": outer, "depth": depth, "count": count, "diameter": 2 * math.sqrt((volume + tubes.volume) / depth / math.pi), "area": tubes.area,
            "peak": found["peak"], "fits": found["peak"] <= choices["tank"]["temperature_limit"]}


def main():
    grids = {"coil": (coil, itertools.product((2.5, 2.75, 3.0, 3.25, 3.5), (12, 14, 16, 18), (1.3, 1.4, 1.5))),
             "air": (air, itertools.product((0.10, 0.15, 0.25), (2.5, 5.0), (0.7, 0.8))),
             "cooler": (cooler, itertools.product((160, 240), (8.0, 10.0), (15.0, 20.0), (1, 2, 3))),
             "tank": (tank, itertools.product((0.10, 0.13, 0.16), (1.8, 2.4, 3.0), (120, 160, 200, 240)))}
    lines = ["# Written by sweep.py. Lengths m, temperatures K, pressure Pa, volume of the tubes of one module m3."]
    with ProcessPoolExecutor(4) as pool:
        for name, (work, cases) in grids.items():
            for row in pool.map(work, list(cases)):
                lines += [f"[[{name}]]", *(f"{k} = {str(v).lower() if isinstance(v, bool) else round(v, 4)}" for k, v in row.items())]
    (HERE / "sweep.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
