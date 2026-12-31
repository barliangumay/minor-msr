"""Coolant salt in the fuel after a broken tube, and pumps that start again with cold salt. Writes leak_restart.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/leak_restart.py [--trial]

Needs leak_keff.toml. A few minutes on WORKERS processes, eight if not set. `--trial`: only the salt of year 30.
Targets P1 to P9: docs/design/design-review.md, eighth round.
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
from old_salt import (  # noqa: E402
    AGES,
    COOLANT_CUTBACK,
    CUTBACK,
    FALL,
    FAR,
    LEFT,
    PUMP_SHUTDOWN,
    RODS,
    RODS_IN,
    salt_of,
)

from minor.data.salt import load_salt  # noqa: E402
from minor.design import leak  # noqa: E402
from minor.design.integral import build, load_choices  # noqa: E402
from minor.design.integral_plant import integral_plant, integral_thermal  # noqa: E402

FUEL_MIDDLE, COOLANT_MIDDLE = 889.25, 787.3  # K
TANK = load_choices()["coolant"]["tank_pressure"]  # Pa over the atmosphere, on the salt where it leaves the modules
DELAY = 5.0  # s from the foot of the coils to the core at full flow: 2.3 m^3 of returns, gap and lower plenum
PURGES = (1e-3, 3e-3)  # m^3/s of helium at the temperature of the salt
SMALL = 1.0  # kg a day
RESTARTS = (60, 300, 1800, 3600)
NEVER = math.inf
AFTER = 600.0  # s that a run goes on after the pumps start again
# leak: s until it is closed; cut: s until the steam is cut back; stop: which pumps; again: s until they start; rods: s or never
LEAKS = {"tube": {"leak": NEVER}, "tube_cut_10_s": {"leak": NEVER, "cut": 10.0}, "tube_cut_30_s": {"leak": NEVER, "cut": 30.0},
         "tube_shut_10_s_cut_10_s": {"leak": 10.0, "cut": 10.0}}
FUEL = {f"fuel_{t}": {"stop": "fuel", "again": t, "cut": CUTBACK, "rods": PUMP_SHUTDOWN} for t in RESTARTS}
BARE = {f"fuel_{t}_no_rods": {"stop": "fuel", "again": t, "cut": CUTBACK} for t in (20, *RESTARTS)}
COOL = {f"coolant_{t}": {"stop": "coolant", "again": t, "cut": COOLANT_CUTBACK, "rods": PUMP_SHUTDOWN} for t in RESTARTS}
CASES = LEAKS | FUEL | BARE | COOL


def worth() -> dict[int, tuple[list[float], list[float]]]:
    """By year of the salt: kg of coolant in the fuel, and what they add to the reactivity, with errors in a third list."""
    found = tomllib.loads((HERE / "leak_keff.toml").read_text(encoding="utf-8"))
    out = {}
    for year in (0, 30):
        clean, error = found[f"boron_0_{year}"]
        masses = [m for m in (0, 1, 3, 10, 30, 100) if f"boron_{m}_{year}" in found]
        out[year] = (masses, [1 / clean - 1 / found[f"boron_{m}_{year}"][0] for m in masses], [math.hypot(error, found[f"boron_{m}_{year}"][1] * (m > 0)) for m in masses])
    return out


def pressures() -> dict:
    """Coolant over fuel at the top and foot of the coils, and the flow through one tube broken at the foot or at the top."""
    built = build()
    size, coil, drops = built["size"], built["coil"], built["drops"]
    fuel, coolant = load_salt("msre_fuel").density(FUEL_MIDDLE), load_salt("nabf4_naf_coolant")
    dense, thick = coolant.density(COOLANT_MIDDLE), coolant.viscosity(COOLANT_MIDDLE)
    gas, high, low = load_choices()["vessel"]["gas_pressure"], size["coil_high"], size["coil_low"]
    bore, out = coil.outer - 2 * coil.wall, {}
    for name, fuel_runs, coolant_runs in (("both_run", 1, 1), ("coolant_stopped", 1, 0), ("fuel_stopped", 0, 1), ("both_stopped", 0, 0)):
        inner = leak.fuel_pressures(gas, size["surface"], high, low, fuel, sum(drops.values()) * fuel_runs, drops["coils"] * fuel_runs)
        outer = leak.coolant_pressures(TANK, high, low, dense, built["duty"]["shell_drop"] * coolant_runs)
        top, foot = (a - b for a, b in zip(outer, inner, strict=True))
        # one end opens into a header at once, the other through the whole tube
        flows = [leak.through_tube(near, bore, 0.0, dense, thick) + leak.through_tube((top + foot) / 2, bore, coil.length, dense, thick) for near in (top, foot)]
        out[name] = {"fuel_top": inner[0], "fuel_foot": inner[1], "coolant_top": outer[0], "coolant_foot": outer[1], "excess_top": top, "excess_foot": foot, "flow": max(flows)}
    return out


def gas(flow: float) -> dict:
    """BF3 after a broken tube, evenly in all of the fuel, with the salt at rest between inlet and outlet."""
    volume, allowed = build()["fuel_volume"], 4e4
    held = allowed * volume * leak.henry(FUEL_MIDDLE)
    row = {"flow": flow, "kg_for_40_kPa": held / leak.borate(1.0), "seconds_for_40_kPa": held / leak.borate(flow)}
    for minutes in (1, 10):
        row[f"pressure_after_{minutes}_min"] = leak.bf3_pressure(leak.borate(flow * 60 * minutes), volume, FUEL_MIDDLE)
    row["gas_flow_if_open"] = leak.borate(flow) * leak.GAS * FUEL_MIDDLE / (leak.ATMOSPHERE + 9e4)  # m^3/s once the salt is full
    row["sodium_fluoride_kg"] = 0.041988 * leak.borate(flow * 600) / 0.5  # half of it used, for all BF3 of 10 min
    for purge in PURGES:
        row[f"purge_days_{purge * 1e3:g}"] = leak.purge_time(volume, FUEL_MIDDLE, purge) / 86400
    return row


def step_of(now: float, again: float) -> float:
    """s: short at the start, when the rods go in and for two minutes after a restart."""
    if now < 120 or again - 1e-9 <= now < again + 120:
        return 0.5
    return min(2.0, again - now) if now < again else 1.0


def one(job: tuple) -> dict:
    name, year, kind, flow = job
    case = CASES[name]
    values = salt_of(year, kind)
    thermal = integral_thermal(freezing=True)
    plant = integral_plant(thermal, values)
    masses, effect, _ = worth()[30 if year > 10 else 0]
    again, cut, rods, shut = case.get("again", 0.0), case.get("cut", NEVER), case.get("rods", NEVER), case.get("leak", 0.0)
    row = {"fuel_high": 0.0, "graphite_high": 0.0, "power_high": 0.0, "fuel_low": NEVER, "coolant_low": NEVER, "reactivity_high": -NEVER}
    last = again + AFTER
    while plant.time < last - 1e-6:
        step = step_of(plant.time, again)
        now = plant.time + step
        leaked = flow * min(max(now - DELAY, 0.0), shut) if "leak" in case else 0.0
        inserted = np.interp(leaked, masses, effect) + RODS * min(max(now - rods, 0) / RODS_IN, 1)
        runs = {k: 1.0 if case.get("stop") != k or now > again + 1e-9 else 0.0 for k in ("fuel", "coolant")}
        given = dict(inserted_reactivity=float(inserted), pump_drive=runs["fuel"], coolant_drive=runs["coolant"],
                     sink_fraction=1 - (1 - LEFT) * min(max(now - cut, 0) / FALL, 1))
        try:
            plant.step(step, **given)
        except (ValueError, RuntimeError) as failure:
            row |= {"stopped_at": plant.time, "why": str(failure).splitlines()[0]}
            break
        fields = {k: f.values for k, f in plant.fields.items()}
        fuel, power = fields["fuel_temperature"], float(fields["power"][0] / 1e6)
        if fuel.min() < 707 and "fuel_freezes_at" not in row:
            row["fuel_freezes_at"] = plant.time
        if fields["coolant_temperature"].min() < 658.2 and "coolant_freezes_at" not in row:
            row["coolant_freezes_at"] = plant.time
        row["fuel_low"], row["coolant_low"] = min(row["fuel_low"], float(fuel.min())), min(row["coolant_low"], float(fields["coolant_temperature"].min()))
        for key, value in (("fuel_high", fuel.max()), ("graphite_high", fields["graphite_temperature"].max())):
            row[key] = max(row[key], float(value))
        row["power_high"] = max(row["power_high"], power)
        if "stop" in case and now > again:
            kinetics = plant.modules["neutronics"]
            total = float(fields["reactivity"][0]) + kinetics._feedback(plant.fields)
            row["reactivity_high"] = max(row["reactivity_high"], 1e5 * total)
            row["power_after"] = max(row.get("power_after", 0.0), power)
        if fuel.max() > FAR:
            row["stopped_at"] = plant.time
            break
    return row | {"fuel_end": float(fuel.max()), "power_end": power}


def text(rows: dict) -> list[str]:
    return [f'{k} = "{v}"' if isinstance(v, str) else f"{k} = {v:.5g}" for k, v in rows.items() if not (isinstance(v, float) and math.isinf(v))]


def main():
    trial = "--trial" in sys.argv
    pressure = pressures()
    flow = max(row["flow"] for row in pressure.values())
    lines = ["# Written by leak_restart.py. Pa over the atmosphere, kg/s, K, MW, pcm, s. kind: temperature coefficients as they are (0), two standard errors weaker (1) or stronger (-1).",
             f"tank_pressure = {TANK:g}"]
    for name, row in pressure.items():
        lines += [f"\n[pressure.{name}]", *text(row)]
    lines += ["\n[gas]", *text(gas(flow))]
    for year, (masses, effect, error) in worth().items():
        per = effect[1] / masses[1]
        row = {"pcm_per_kg": 1e5 * per, "pcm_per_kg_error": 1e5 * error[1] / masses[1], "pcm_a_day_of_a_small_leak": 1e5 * per * SMALL, "kg_boron_for_1000_pcm": -0.01 / per * leak.borate(1) * leak.BORON}
        lines += [f"\n[worth.year_{year}]", f"kg = {masses}", f"pcm = {[round(1e5 * e, 1) for e in effect]}", f"error = {[round(1e5 * e, 1) for e in error]}", *text(row)]
        found = tomllib.loads((HERE / "leak_keff.toml").read_text(encoding="utf-8"))
        clean, thin = found[f"boron_0_{year}"], found[f"sodium_2000_{year}"]
        lines += [f"sodium_of_2000_kg = {1e5 * (1 / clean[0] - 1 / thin[0]):.1f}", f"sodium_error = {1e5 * math.hypot(clean[1], thin[1]):.1f}"]
    jobs = [(name, year, kind, flow) for name in CASES for year in ((30,) if trial else AGES) for kind in ((0,) if trial else (0, 1) if name in LEAKS else (0, -1))]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as pool:
        for job, row in zip(jobs, pool.map(one, jobs, chunksize=1), strict=True):
            lines += ["\n[[run]]", f'case = "{job[0]}"', f"year = {job[1]}", f"kind = {job[2]}", *text(row)]
            if trial:
                print(job[0], {k: round(v, 1) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    if not trial:
        (HERE / "leak_restart.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        print("\n".join(lines[: lines.index("\n[[run]]")]))


if __name__ == "__main__":
    main()
