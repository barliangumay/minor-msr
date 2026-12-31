"""After a drain with no power, one gas cooler lost, boron trifluoride in the hall. Writes without_power.toml.

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/without_power.py       two minutes, three processes; needs OpenMC, which offgas.py loads

Coolant flows by its own weight past coolers that radiate to boiling water (minor/design/coolant_alone.py). Heat of the noble
metals on the coils from offgas.toml, after a week with the slope of later.toml. Targets Y1 to Y6: docs/design/design-review.md, twenty-second round.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import math  # noqa: E402
import sys  # noqa: E402
import tomllib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from minor.data.salt import load_salt  # noqa: E402
from minor.design import containment as c  # noqa: E402
from minor.design.coolant_alone import STEAM, cool_down, radiated  # noqa: E402
from minor.design.integral import build, build_cooler, load_choices, load_operation, size_coil  # noqa: E402
from minor.design.integral_plant import integral_thermal  # noqa: E402
from minor.design.smr import load_limits  # noqa: E402

ON_METAL, DRAINED, DAY = 0.4, 270.0, 86400.0  # as in offgas.py
AREAS = (6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0)  # m^2 of cooler in both loops together
BRICK, DROPS, BF3, SALT_MOL = 0.05 / 0.3, 0.02, 0.0678, 0.92 / 0.10440  # m^2 K/W; -; kg/mol; mol of BF3 in a kg of salt
LEAK, DISTANCE = 1e-3 / DAY, 500.0  # share a second; m
read = lambda name: tomllib.loads((HERE / f"{name}.toml").read_text(encoding="utf-8"))  # noqa: E731


def heat_on_coils():
    """W on all coils, t s after the vessel is empty. The fissile nuclide that gives more."""
    found = read("offgas")
    metal = max((found["metals_U235"], found["metals_Pu239"]), key=lambda m: m["after_3600_s"])
    known = {float(k.split("_")[1]): v for k, v in metal.items()}
    known[1.0] = known.pop(0.0)
    late = {float(k.split("_")[1]): v for k, v in read("later")["metals_W"].items()}
    times, week = sorted(known), 7 * DAY
    known |= {t: known[week] * v / late[week] for t, v in late.items() if t > week}
    times = np.array(sorted(known))
    values = np.log([ON_METAL * known[t] for t in times])
    return lambda t: math.exp(np.interp(math.log(t + DRAINED), np.log(times), values))


def alone(area: float) -> dict[str, float]:
    choices, limits = load_choices(), load_operation()
    coil = size_coil(choices, limits)[0]
    heat, network, salt = heat_on_coils(), integral_thermal(freezing=True).coolant, load_salt("nabf4_naf_coolant")
    start = 787.0  # K, mean of the coolant in operation
    run = cool_down(network, heat, "shell", "steam_generator", area, start, 30 * DAY)
    film = 3.66 * salt.conductivity(800.0) / coil.outer  # W/(m^2 K), salt that hardly moves
    load = np.array([heat(t) for t in run["time"]]) / coil.area / int(choices["exchanger"]["modules"])
    metal, week = run["coils"] + load / film, run["time"] <= 7 * DAY
    frozen = np.flatnonzero(run["coldest"] < salt.liquidus)
    return {"area": area, "hottest_metal": metal.max(), "hottest_metal_at_h": run["time"][metal.argmax()] / 3600, "coldest_in_7_days": run["coldest"][week].min(),
            "days_until_it_freezes": run["time"][frozen[0]] / DAY if frozen.size else 30.0, "flow_after_an_hour": float(np.interp(3600, run["time"], run["flow"])),
            "water_in_7_days": float(np.interp(7 * DAY, run["time"], run["taken"])) / STEAM, "lost_in_operation": float(radiated(start)) * area, "film": film}


def one_cooler_lost(share: float, coolers: int) -> dict[str, float]:
    """Gas of the closed circuit when the reactor runs at `share` of its power. Both streams mix in the coolers."""
    from offgas import tank_walls

    found, choices = read("offgas"), load_choices()
    heat = share * max(found[f"heat_{f}"]["tank"] for f in ("U235", "Pu239"))
    tank, vessel = tank_walls(heat, coolers), build()["air"]
    flow = tank["gas_flow"] + vessel["flow"]
    mixed = (tank["gas_flow"] * tank["gas_outlet"] + vessel["flow"] * vessel["outlet"]) / flow
    out = build_cooler(choices | {"air": choices["air"] | {"stacks": coolers}}).cool(mixed, flow)
    return {"tank_wall": tank["wall"], "gas_in": mixed, "gas_outlet": out["gas_outlet"], "watts": out["heat"]}


def spilled(drops: float) -> dict[str, float]:
    part, loop, salt = load_choices()["containment"], read("containment")["spill"]["loop"], load_salt("nabf4_naf_coolant")
    hall = c.Hall(part["radius"], part["height"], part["dome"])
    found = c.spill(hall, loop["mass"], loop["hot"], salt.liquidus, salt.fusion, salt.heat_capacity(800.0), salt.conductivity(800.0), 1850.0, drops=drops, brick=BRICK,
                    end=2 * DAY, vapour=c.boron_trifluoride, vapour_of_drops=drops * loop["mass"] * SALT_MOL)
    grams = 1e3 * BF3 * found["vapour_mol"]
    return {k: found[k] for k in ("peak_pressure", "vapour_mol", "vapour_mol_after_an_hour", "gas_peak")} | {
        "vapour_kg": grams / 1e3, "in_the_hall_g_per_m3": grams / hall.volume, "at_500_m_mg_per_m3": 1e3 * grams * LEAK * c.thinning(DISTANCE), "share_of_the_salt": found["vapour_mol"] / loop["mass"] / SALT_MOL}


def main():
    out = {}
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "3"))) as pool:
        for row in pool.map(alone, AREAS):
            out[f"cooler_{row['area']:g}_m2"] = row
        spills = {d: pool.submit(spilled, d) for d in (0.0, DROPS)}
        for drops, job in spills.items():
            out[f"spill_{100 * drops:g}_percent_drops"] = job.result()
    out["reactor"] = {"power": load_limits()["thermal_power"], "heat_on_coils_after_an_hour": heat_on_coils()(3600 - DRAINED)}
    for coolers in (3, 2):
        for share in (1.0, 0.75, 0.5, 0.25, 0.0) if coolers == 2 else (1.0,):
            out[f"coolers_{coolers}_power_{100 * share:g}"] = one_cooler_lost(max(share, 1e-3), coolers)
    lines = ["# Written by without_power.py. K, kg/s, kg, W, Pa, mol, m^2."]
    for name, row in out.items():
        lines += [f"\n[{name}]", *(f"{k} = {v:.5g}" for k, v in row.items())]
    (HERE / "without_power.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(line for line in lines if line))


if __name__ == "__main__":
    main()
