"""The week without power with fuel and coolant that go round by themselves. Writes week.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/week.py

Targets W1 to W9: docs/design/design-review.md, forty-third round. Model: minor/design/week_alone.py.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402
import tomllib  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

import freeze  # noqa: E402
import numpy as np  # noqa: E402
from uncertain import other  # noqa: E402

from minor.components.network import Network  # noqa: E402
from minor.design import integral, week_alone  # noqa: E402
from minor.design.coolant_alone import cool_down  # noqa: E402
from minor.design.integral_plant import integral_plant, integral_thermal  # noqa: E402
from minor.design.smr import load_limits  # noqa: E402

HERE = Path(__file__).parent
RADIATOR = integral.load_choices()["coolant_radiator"]["count"] * integral.load_choices()["coolant_radiator"]["area"] / 2  # m^2 in each of two loops


@lru_cache
def running():
    """The plant at full power: the network, its temperatures, and how much warmer the graphite is than the salt."""
    warnings.simplefilter("ignore")
    thermal = integral_thermal(freezing=True)
    plant = integral_plant(thermal)
    fields = {n: plant.fields[n].values.copy() for n in ("fuel_temperature", "coolant_temperature", "graphite_temperature")}
    return thermal, fields


SECOND = integral.load_choices()["coolant_radiator"]["second_area"]  # m^2 in each loop behind a flap
FLAP = tuple(integral.load_choices()["coolant_radiator"][k] for k in ("flap_shut", "flap_open", "flap_leak"))
GRAPHITE = 0.30  # both sides, doubt of its conductivity as in minor_smr.toml


def draws() -> list[dict[str, float]]:
    """Those of freeze.py, and the conductivity of the graphite with them."""
    more = 1 + np.random.default_rng(freeze.SEED + 9).uniform(-GRAPHITE, GRAPHITE, freeze.RUNS)
    return [row | {"graphite_conductivity": float(k)} for row, k in zip(freeze.drawn(), more, strict=True)]


def run(job: dict) -> dict:
    """One week. `coolers`: of the gas circuit; `loops`: 0, 1 or 2 of the coolant that work; `area`, `behind`: m^2 of cooler in each loop, always on and behind a flap; `by`: factors on the data."""
    by = job.get("by", {})
    choices = integral.load_choices()
    choices["air"]["stacks"] = job.get("coolers", 4)
    choices["air"]["emissivity"] *= by.get("emissivity", 1.0)
    for (part, key), value in job.get("change", {}).items():
        choices[part][key] = value
    kept = {n: getattr(integral, n) for n in ("NITROGEN", "build_cooler", "GRAPHITE_DENSITY")}
    try:
        integral.NITROGEN = replace(kept["NITROGEN"], conductivity=kept["NITROGEN"].conductivity * by.get("heat_transfer", 1.0))
        integral.build_cooler = lambda c: replace(kept["build_cooler"](c), gas=integral.NITROGEN)
        integral.GRAPHITE_DENSITY = kept["GRAPHITE_DENSITY"] * by.get("graphite_density", 1.0)
        built = plant(choices, by, job.get("cells", 1.0))
    finally:
        for n, v in kept.items():
            setattr(integral, n, v)
    power, more, loops = load_limits()["thermal_power"], by.get("decay_heat", 1.0) * job.get("hotter", 1.0), job.get("loops", 0)
    area, later = job.get("area", RADIATOR), None
    if "shut" in job:  # day from which fewer gas coolers work, and how many
        day, choices["air"]["stacks"] = job["shut"]
        table = week_alone.gas_table(choices, integral.work_out(choices))[0] if choices["air"]["stacks"] else 0.0 * week_alone.GRID
        later = (day * 86400, table)
    found = week_alone.week(built, power, loops * area * by.get("emissivity", 1.0), loops / 2, heat=lambda t: more * integral.afterheat(t, power), films=by.get("heat_transfer", 1.0) * job.get("films", 1.0),
                            finer=job.get("finer", 1.0), lumped=job.get("lumped", False), hurry=job.get("hurry", False),
                            days=job.get("days", 7.0), until_frozen=job.get("until_frozen", False), behind=loops * job.get("behind", SECOND) * by.get("emissivity", 1.0), flap=job.get("flap", FLAP), clogs=job.get("clogs", False), later=later)
    cold = lambda values, least: float(np.append(found["time"][values < least], 604800.0)[0] / 86400)  # noqa: E731
    day = found["time"] <= 86400
    heat = {f"{k}_GJ_first_day": float((found[k] * np.diff(found["time"], prepend=0.0))[day].sum() / 1e9) for k in ("made", "to_gas", "to_water")}
    return heat | {"fuel_freezes_d": cold(found["coldest"], built.fuel.salt.liquidus), "coolant_freezes_d": cold(found["coolant_coldest"], built.coolant.salt.liquidus) if loops else 7.0,
            "graphite": found["peak"], "after_h": found["peak_time"] / 3600, "wall": found["wall_peak"], "fuel_hottest": float(found["hottest"].max()), "fuel_coldest": float(found["coldest"].min()),
            "coolant_hottest": float(found["coolant_hottest"].max()), "coolant_coldest": float(found["coolant_coldest"].min()), "water": found["water"], "balance": found["balance"],
            "over_850_h": float(np.diff(found["time"], prepend=0.0)[found["wall"] > 850].sum() / 3600)}


def plant(choices: dict | None = None, by: dict | None = None, cells: float = 1.0) -> week_alone.Plant:
    """`by`: factors on the data, as in freeze.py."""
    warnings.simplefilter("ignore")
    choices, by = copy.deepcopy(choices or integral.load_choices()), by or {}
    built, limits = integral.work_out(choices), load_limits()
    thermal, fields = running()
    size, coil = built["size"], built["coil"]
    salt = other(thermal.fuel.salt, "fuel", by)
    gap = built["volumes"]["standoff"] + built["volumes"]["groove"]
    pipes = week_alone.split_gap(thermal.fuel.pipes, gap, size["end"], size["core"])
    if cells != 1.0:
        pipes = [replace(p, cells=max(round(p.cells * cells), 2)) for p in pipes]
    fuel = Network(pipes, salt, 900.0)
    fuel.loss_drop = fuel.loss_drop * by.get("losses", 1.0)
    start = []
    for p in pipes:
        old = fields["fuel_temperature"][thermal.fuel.cells["returns" if p.name == "gap" else p.name]]
        start.append(np.interp((np.arange(p.cells) + 0.5) / p.cells, (np.arange(len(old)) + 0.5) / len(old), old))
    coolant, second = thermal.coolant, fields["coolant_temperature"]
    if cells != 1.0:
        fine = Network([replace(p, cells=max(round(p.cells * cells), 2)) for p in coolant.pipes], coolant.salt, 800.0)
        second = np.concatenate([np.interp((np.arange(p.cells) + 0.5) / p.cells, (np.arange(q.cells) + 0.5) / q.cells, second[coolant.cells[p.name]]) for p, q in zip(fine.pipes, coolant.pipes, strict=True)])
        coolant = fine
    table, area = week_alone.gas_table(choices, built)
    f, radius = size["salt_fraction"], size["core"]
    diameter = 2 * size["pitch"] * math.sqrt(f / math.pi)
    core_graphite = (1 - f) * math.pi * radius**2 * 2 * radius * integral.GRAPHITE_DENSITY
    hx = thermal.joints[0][0]
    metal = math.pi * coil.outer * coil.length * coil.tubes * size["modules"]
    between = coil.outer / 2 * math.log(coil.outer / coil.inner) / coil.wall_conductivity + hx.fouling
    steel = tomllib.loads((HERE / "vessel_wall.toml").read_text(encoding="utf-8"))["metal"]["conductivity"]
    graphite = fields["graphite_temperature"]
    over = float(graphite.mean() - fields["fuel_temperature"][thermal.fuel.cells["core"]].mean())
    return week_alone.Plant(fuel, coolant, np.concatenate(start), second, core_graphite, built["masses"]["graphite"] - core_graphite,
                            (4 * f * math.pi * radius**2 * 2 * radius / diameter, diameter), (radius, size["reflector"], size["inner"]), 2 * size["end"],
                            by.get("graphite_conductivity", 1.0) * limits["graphite_conductivity"], (metal, coil.outer, coil.inner, between), size["wall"], steel, table, area, over)


OLDER = {"behind": 0.0}
SHUT = (3, 1)  # day, gas coolers that go on
CASES = {
    "lumped": {"lumped": True}, "dead": {}, "dead_fine": {"cells": 2.0}, "dead_three_coolers": {"coolers": 3},
    "one_loop": {"loops": 1}, "one_loop_fine_cells": {"loops": 1, "cells": 2.0}, "one_loop_fine_steps": {"loops": 1, "finer": 2.0},
    "two_loops": {"loops": 2}, "fault": {"loops": 1, "coolers": 3, "hotter": 1.1}, "fault_fine_cells": {"loops": 1, "coolers": 3, "hotter": 1.1, "cells": 2.0},
    "first_coolers_only": {"loops": 1} | OLDER, "first_coolers_only_two_loops": {"loops": 2} | OLDER, "first_coolers_only_fault": {"loops": 1, "coolers": 3, "hotter": 1.1} | OLDER,
    "always_open_12_m2": {"loops": 1, "area": 12.0} | OLDER,
    "half_films": {"loops": 1, "films": 0.5}, "double_films": {"loops": 1, "films": 2.0},
    "head_bare_of_lagging": {"loops": 1, "change": {("vessel", "lagging_head"): 1.0}} | OLDER, "eight_fins": {"loops": 1, "change": {("guard", "fins"): 8.0}} | OLDER,
    "gas_shut": {"loops": 1, "shut": SHUT}, "gas_shut_two_loops": {"loops": 2, "shut": SHUT}, "gas_shut_fault": {"loops": 1, "coolers": 3, "hotter": 1.1, "shut": SHUT},
    "gas_shut_dead": {"shut": SHUT}, "gas_all_shut": {"loops": 1, "shut": (3, 0)},
}


def drained(area: float, behind: float) -> dict:
    """The coolant loops after a drain: only the noble metals on the coils give heat. m^2 in both loops together."""
    from without_power import heat_on_coils

    network = running()[0].coolant
    found = cool_down(network, heat_on_coils(), "shell", "steam_generator", area, 787.0, 20 * 86400.0, behind=behind, flap=FLAP)
    frozen = np.append(found["time"][found["coldest"] < network.salt.liquidus], 20 * 86400.0)[0]
    return {"coldest_in_7_days": float(found["coldest"][found["time"] <= 7 * 86400].min()), "days_until_it_freezes": float(frozen) / 86400}


def shown(value) -> str:
    if isinstance(value, np.ndarray):
        return f"[{', '.join(f'{v:.5g}' for v in value)}]"
    return str(value) if isinstance(value, int) else f"{float(value):.5g}"


def main():
    drawn, out, spread = draws(), {}, {"one_loop": {"loops": 1}, "fault": CASES["fault"], "first_coolers_only": {"loops": 1} | OLDER, "dead": {}}
    running()
    jobs = [job | {"by": by, "hurry": True} for job in spread.values() for by in drawn]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "6")), mp_context=multiprocessing.get_context("fork")) as pool:
        after = {name: pool.submit(drained, *areas) for name, areas in {"drained": (2 * RADIATOR, 2 * SECOND), "drained_always_open": (2 * RADIATOR + 2 * SECOND, 0.0)}.items()}
        named = pool.map(run, CASES.values())
        weeks = list(pool.map(run, jobs, chunksize=2))
        for name, row in zip(CASES, named, strict=True):
            out[name] = row
        out |= {name: job.result() for name, job in after.items()}
    for k, name in enumerate(spread):
        rows = weeks[k * len(drawn) : (k + 1) * len(drawn)]
        graphite, wall = (np.array([r[w] for r in rows]) for w in ("graphite", "wall"))
        out[f"draws_{name}"] = {"runs": len(rows), "graphite_worst": graphite.max(), "graphite_middle": np.median(graphite), "wall_worst": wall.max(), "wall_middle": np.median(wall),
                                "over_1023_K": int((graphite > 1023.15).sum()), "over_900_K": int((wall > 900).sum()), "graphite": graphite, "wall": wall}
    lines = ["# Written by week.py. K, kg, h, d; the draws end when the graphite has passed its peak."]
    for name, row in out.items():
        lines += [f"\n[{name}]", *(f"{k} = {shown(v)}" for k, v in row.items())]
    (HERE / "week.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = ["# Written by studies/minor_smr_integral/week.py, cells half as wide. One of two coolant loops works; fault: one gas cooler lost and 10 % more decay heat too. K, s."]
    for name, case in (("plain", "one_loop_fine_cells"), ("fault", "fault_fine_cells")):
        lines += [f"\n[{name}]", f"peak = {out[case]['graphite']:.5g}", f"peak_time = {3600 * out[case]['after_h']:.5g}", f"wall_peak = {out[case]['wall']:.5g}"]
    (HERE.parents[1] / "minor" / "data" / "minor_smr_week.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
