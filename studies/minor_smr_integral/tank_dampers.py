"""Dampers on the tubes of the drain tank, moved by the gas itself: hottest salt, freezing, fluorine. Writes tank_dampers.toml.

    PYTHONPATH=. uv run python studies/minor_smr_integral/tank_dampers.py      about a minute

Targets M1 to M5: docs/design/design-review.md. Decay heat is known to 1e7 s (116 days).
"""

import math
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).parent
DAY = 86400.0
LAST = 1e7  # s
FIRST = (690.0, 740.0, 0.05)  # chosen before the runs
MOLE = 0.0417  # kg
INSULATION = 0.1 / 0.2  # W/(m2 K), 20 cm with 0.1 W/(m K), assumed
STUCK = 0.1
FREE = (20, 30, 40, 50)  # %
DAMPERS = {"none": None, "first": FIRST, "leak_2": (690.0, 740.0, 0.02), "leak_10": (690.0, 740.0, 0.10), "later": (650.0, 700.0, 0.05),
           "tight": (690.0, 740.0, 0.005)}


def cases() -> dict[str, tuple]:
    """name: damper, coolers that work, how a tenth of the dampers sticks"""
    found = {name: (damper, 3, None) for name, damper in DAMPERS.items()}
    for name in DAMPERS:
        if name != "none":
            found |= {f"{name}.one_cooler_lost": (DAMPERS[name], 2, None), f"{name}.stuck_shut": (DAMPERS[name], 3, "shut"),
                      f"{name}.stuck_open": (DAMPERS[name], 3, "open")}
    found["first.all_shut"] = (FIRST, 3, "all shut")
    for free in FREE:  # what a larger opening that always stays free does
        damper = (*FIRST[:2], free / 100)
        found |= {f"free_{free}.working": (damper, 3, None), f"free_{free}.all_shut": (damper, 3, "all shut")}
    return found


def run(case: tuple, spacing: float = 20.0) -> dict[str, float]:
    from as_drawn import build, load_choices

    from minor.data.salt import load_salt
    from minor.design.drain import fluorine_stays, hold
    from minor.design.integral import afterheat, drain_tubes, load_operation
    from minor.design.smr import load_limits

    warnings.simplefilter("ignore")
    damper, coolers, stuck = case
    built, choices, salt = build(), load_choices(), load_salt("msre_fuel")
    size, mass, power = built["size"], built["masses"]["salt"], load_limits()["thermal_power"]
    choices["air"] = choices["air"] | {"stacks": coolers}
    draft = size["ground"] + size["cooler_height"] - (size["tank_top"] - size["tank_depth"] / 2)
    tubes = replace(drain_tubes(choices, draft), damper=damper)
    parts = [(1.0, tubes)]
    if stuck == "all shut":
        parts = [(1.0, tubes.held(damper[2]))]
    elif stuck:
        parts = [(1 - STUCK, tubes), (STUCK, tubes.held(damper[2] if stuck == "shut" else 1.0))]
    radius = size["tank_outer"]
    steel = INSULATION * 2 * math.pi * radius * (radius + size["tank_top"] - size["tank_bottom"])
    hot = load_operation()["outlet_temperature"]
    found = hold(parts, salt, mass, hot, lambda t: afterheat(t, power), choices["tank"]["start"], LAST, steel, spacing=spacing)
    needed = [(row[2] - fluorine_stays(2 * row[3] / mass * MOLE), row[0]) for row in found["trace"]]  # twice the yield
    end = found["trace"][-1]
    # heat that keeps the coldest salt at 473 K, once all is frozen
    low, high = 473.0, 700.0
    for _ in range(12):
        middle = (low + high) / 2
        low, high = (middle, high) if min(tube.remove(salt, middle)["wall"] for _, tube in parts) < 473 else (low, middle)
    warm = sum(share * tube.remove(salt, high)["heat"] for share, tube in parts) + steel * (high - tubes.inlet)
    return {"peak": found["peak"], "crust_days": (found["crust"] or math.inf) / DAY, "freezes_days": (found["freezes"] or math.inf) / DAY, "frozen_days": (found["frozen"] or math.inf) / DAY,
            "coldest_wall": found["coldest_wall"], "over_fluorine": min(needed)[0], "end_salt": end[1], "end_wall": end[2], "end_molten": end[4],
            "end_heat": end[3], "heat_for_473_K": warm}


def main():
    with ProcessPoolExecutor(8) as pool:
        jobs = {name: pool.submit(run, case) for name, case in cases().items()}
        out = {name: job.result() for name, job in jobs.items()}
    for name in DAMPERS:
        if name != "none":
            each = {k: out[f"{name}.{k}"] for k in ("one_cooler_lost", "stuck_shut", "stuck_open")}
            out[f"{name}.targets"] = {
                "M1": max(out[name]["peak"], each["one_cooler_lost"]["peak"]) <= 1013, "M2": out[name]["crust_days"] >= 30,
                "M3": each["stuck_shut"]["peak"] <= 1033, "M4": each["stuck_open"]["freezes_days"] >= 7, "M5": out[name]["coldest_wall"] > 473}
    lines = ["# Written by tank_dampers.py. K, days, W; a peak over 1200 K is outside the table and only means far too hot; share molten at the end (116 days); over_fluorine: K of the wall over the need;\n# heat_for_473_K: decay heat that keeps the coldest salt there."]
    for name in sorted(out, key=lambda n: [*DAMPERS, *(f"free_{f}" for f in FREE)].index(n.split(".")[0])):
        lines += [f"\n[{name}]", *(f"{k} = {str(v).lower() if isinstance(v, bool) else f'{v:.5g}'}" for k, v in out[name].items())]
    (HERE / "tank_dampers.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    main()
