"""Heat of the steam from 100 to 50 % and back, with no rod and no pump touched. Writes load_following.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/load_following.py [--trial]

The plant model knows the share of the steam generators in use. Half of them still take two thirds of the heat, since the coolant
gets hotter. So the share is set anew each second to take the heat that is asked for.

Ten minutes on WORKERS processes, eight if not set. Targets F1 to F4: docs/design/design-review.md, twenty-first round.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from old_salt import salt_of  # noqa: E402

from minor.design.integral_plant import integral_plant, integral_thermal  # noqa: E402

LOW, HOLD, REST = 0.5, 1800.0, 900.0  # share of the heat; s at half load; s after it is back
SPEEDS, YEARS, KINDS = (5.0, 10.0), (1, 5.5, 16.5, 30), (1, -1)  # per cent a minute; coefficients two standard errors weaker, stronger
STEP, SETTLES = 1.0, 600.0  # s


def steam(now: float, way: float) -> float:
    """Share of the full heat asked for `now` s after the start; `way`: s for the change."""
    down = 1 - (1 - LOW) * min(now / way, 1)
    return down + (1 - LOW) * min(max(now - way - HOLD, 0) / way, 1)


def open_heat(thermal, plant) -> float:
    """Heat that all steam generators in full use would take now, W."""
    x = np.zeros(thermal.size)
    x[thermal.at_coolant] = plant.fields["coolant_temperature"].values
    return float((thermal.sink * x - thermal.sink_heat).sum())


def one(job: tuple) -> dict:
    """`job`: year, kind, per cent a minute and, if the fuel pumps slow down too, how much of the change they follow."""
    year, kind, speed, follow = (*job, 0.0)[:4]
    thermal = integral_thermal(freezing=True)
    plant = integral_plant(thermal, salt_of(year, kind))
    back, way = thermal.fuel.cells["returns"].start, 100 * (1 - LOW) / speed * 60
    whole = open_heat(thermal, plant)
    full = float(plant.fields["power"].values[0])
    row = {"fuel_high": 0.0, "graphite_high": 0.0, "fuel_low": 9e9, "coolant_low": 9e9, "coolant_high": 0.0, "wall_low": 9e9, "wall_high": 0.0, "power_high": 0.0}
    marks = {"settled_low": way + SETTLES, "end_of_hold": way + HOLD, "settled_full": 2 * way + HOLD + SETTLES, "end": 2 * way + HOLD + REST}
    while plant.time < marks["end"] - 1e-6:
        share = steam(plant.time + STEP, way) * whole / open_heat(thermal, plant)
        drive = 1 - follow * (1 - steam(plant.time + STEP, way))
        plant.step(STEP, sink_fraction=share, pump_drive=drive, coolant_drive=1.0, inserted_reactivity=0.0)
        fields = {k: plant.fields[k].values for k in ("fuel_temperature", "graphite_temperature", "coolant_temperature", "power")}
        fuel, cold = fields["fuel_temperature"], fields["coolant_temperature"]
        for key, value in (("fuel_high", fuel.max()), ("graphite_high", fields["graphite_temperature"].max()), ("coolant_high", cold.max()), ("wall_high", fuel[back]), ("power_high", fields["power"][0] / full)):
            row[key] = max(row[key], float(value))
        for key, value in (("fuel_low", fuel.min()), ("coolant_low", cold.min()), ("wall_low", fuel[back])):
            row[key] = min(row[key], float(value))
        for name, time in marks.items():
            if abs(plant.time - time) < STEP / 2:
                row |= {f"generators_{name}": share, f"power_{name}": float(fields["power"][0]) / full, f"outlet_{name}": float(fuel.max()), f"inlet_{name}": float(fuel[back]), f"coolant_low_{name}": float(cold.min())}
    return row


def main():
    trial = "--trial" in sys.argv
    jobs = [(30, 1, 5.0)] if trial else [(y, k, s) for s in SPEEDS for y in YEARS for k in KINDS]
    lines = ["# Written by load_following.py. K; power over full power. kind: coefficients two standard errors weaker (1) or stronger (-1). speed: per cent a minute."]
    with ProcessPoolExecutor(1 if trial else int(os.environ.get("WORKERS", "8"))) as pool:
        for (year, kind, speed), row in zip(jobs, pool.map(one, jobs), strict=True):
            lines += ["\n[[run]]", f"year = {year}", f"kind = {kind}", f"speed = {speed:g}", *(f"{k} = {v:.5g}" for k, v in row.items())]
    if trial:
        print("\n".join(lines))
    else:
        (HERE / "load_following.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
