"""The plant in one vessel when fuel pumps stop, with the design as it is in the data file. Writes plant.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/plant.py

About a minute on WORKERS processes, four if not set.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import math  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

from minor.design.integral import load_operation  # noqa: E402
from minor.design.integral_plant import integral_plant, integral_thermal  # noqa: E402

HERE = Path(__file__).parent
DELAY = load_operation()["steam_cutback_delay"]
FALL, LEFT = 30.0, 0.05  # s for the steam to fall, and what is left of it
# options of the model, delay of the steam in s (None: it stays), drives of the pumps
CASES = {
    "all_pumps_full_steam": ({}, None, 0.0),
    "all_pumps": ({}, DELAY, 0.0),
    "all_pumps_fast_coast": ({"coast_time": 2.5}, DELAY, 0.0),
    "all_pumps_fast_coast_steam_10_s_late": ({"coast_time": 2.5}, DELAY + 10, 0.0),
    "all_pumps_steam_30_s_late": ({}, DELAY + 30, 0.0),
    "one_pump": ({}, None, [0.0, 1.0, 1.0]),
    "one_pump_valve_stuck_open": ({"check_valves": False}, None, [0.0, 1.0, 1.0]),
}


def one(name: str) -> dict:
    options, delay, drive = CASES[name]
    thermal = integral_thermal(freezing=True, **options)
    plant = integral_plant(thermal)
    cells, liquidus = thermal.fuel.cells["core"], thermal.fuel.salt.liquidus
    fuel, flow = plant.fields["fuel_temperature"].values, plant.fields["mass_flow_rate"].values[0]
    row = {"core_inlet": fuel[cells][0], "core_outlet": fuel[cells][-1], "flow": flow}
    low, high, frozen = math.inf, 0.0, math.inf
    while plant.time < 160:
        now = plant.time + 0.5
        steam = 1.0 if delay is None else 1 - (1 - LEFT) * min(max(now - delay, 0) / FALL, 1)
        plant.step(0.5, inserted_reactivity=0.0, pump_drive=drive, coolant_drive=1.0, sink_fraction=steam)
        fuel = plant.fields["fuel_temperature"].values
        low, high = min(low, fuel.min()), max(high, fuel.max())
        if frozen == math.inf and plant.fields["fuel_solid_fraction"].values.max() > 0:
            frozen = plant.time
    pumps = {p.name: q for p, q in zip(thermal.fuel.pipes, plant.fields["pipe_flow_rate"].values, strict=True)}
    return row | {"lowest_fuel": low, "above_liquidus": low - liquidus, "highest_fuel": high, "freezes_at": frozen,
                  "final_flow_share": plant.fields["mass_flow_rate"].values[0] / flow, "final_flow_stopped_pump": pumps["pump_a"],
                  "final_power_MW": plant.fields["power"].values[0] / 1e6}


def main():
    lines = [f"# Written by plant.py. K, s, kg/s. The steam starts to fall {DELAY:g} s after the pumps stop unless named."]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "4"))) as pool:
        for name, row in zip(CASES, pool.map(one, CASES), strict=True):
            lines += [f"[{name}]", *(f"{k} = {v:.5g}" for k, v in row.items())]
    (HERE / "plant.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
