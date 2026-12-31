"""Margins of the layout in one vessel, calculated again, and what single changes do. Writes review.toml.

    PYTHONPATH=. uv run python studies/minor_smr_integral/review.py

About two minutes on WORKERS processes, six if not set. Targets: docs/design/design-review.md. The design is the one of before the review.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import tomllib  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from minor.data.salt import SaltRangeWarning  # noqa: E402
from minor.design import integral, integral_plant  # noqa: E402
from minor.design.reference import load_design  # noqa: E402
from minor.design.smr import assess, load_limits, temperature_margin  # noqa: E402

HERE = Path(__file__).parent
BURNUP = HERE.parent / "minor_smr_burnup" / "long_life_purge10_vessel.toml"
SPARE = 0.95  # needed over built, target R2
# the design as it was at the time of the review; five of the changes were adopted afterwards
BEFORE = {"tank.damper_leak": 1.0, "operation.outlet_temperature": 949.8, "pump.check_valves": 0, "air.stack": 20.0, "concrete.wall": 2.1, "concrete.deck": 1.8,
          "vessel.standoff": 0.00635, "vessel.downcomer": 0}
LIMITS = load_limits()

# name: changes of the layout ("part.key") and of the limits (no dot)
FIRST = {"outlet_temperature": 939.8, "vessel.least_wall": 0.063, "concrete.wall": 2.2, "concrete.deck": 1.9}
CASES = {
    "design": {},
    "outlet_10_K_lower": {"outlet_temperature": 939.8},
    "outlet_20_K_lower": {"outlet_temperature": 929.8},
    "both_10_K_lower": {"outlet_temperature": 939.8, "inlet_temperature": 828.7},
    "vessel_wall_60_mm": {"vessel.least_wall": 0.060},
    "vessel_wall_63_mm": {"vessel.least_wall": 0.063},
    "concrete_2.2_and_1.9_m": {"concrete.wall": 2.2, "concrete.deck": 1.9},
    "fins_7": {"guard.fins": 7.0},
    "guard_gap_0.10_m": {"guard.gap": 0.10},
    "stack_30_m": {"air.stack": 30.0},
    "coolers_4": {"air.stacks": 4},
    "cooler_channels_320": {"cooler.channels": 320},
    "combined_first_try": FIRST,
    "combined": FIRST | {"air.stack": 30.0},
}
ROUGH = {"air.emissivity": 0.7, "air.stacks": -1}  # R3; -1: one less than built
HOT_DAY = {"air.inlet": 323.15, "air.stacks": -1}  # R4


READ = integral.load_choices  # from the data file


def changed(case: dict) -> tuple[dict, dict]:
    choices = copy.deepcopy(READ())
    for name, value in (BEFORE | case).items():
        part, key = name.split(".") if "." in name else ("operation", name)
        choices[part][key] = choices[part][key] + value if value == -1 else value
    return choices, LIMITS | choices["operation"]


def with_choices(choices: dict):
    """The plant model reads the data file; a study may put its own choices there."""
    integral.load_choices = integral_plant.load_choices = lambda: choices


def core_peaks(burnup: Path = BURNUP) -> dict[str, np.ndarray]:
    steps = tomllib.loads(burnup.read_text(encoding="utf-8"))["step"]
    years = np.array([s["year"] for s in steps])
    weight = np.gradient(years)
    return {n: np.array([s[n] for s in steps]) for n in ("power_peak", "power_radial", "fast_flux")} | {"weight": weight / weight.sum()}


def graphite(limits: dict, core: dict | None = None, burnup: Path = BURNUP) -> dict[str, float]:
    """Hottest graphite in operation with the margin for doubts: at the mean peak of 30 years and in the worst year."""
    core, peaks = core or load_design()["core"], core_peaks(burnup)
    mean = {n: np.array([(peaks[n] * peaks["weight"]).sum()]) for n in ("power_peak", "power_radial", "fast_flux")}
    every = {n: peaks[n] for n in mean}
    found = {}
    for name, state in (("mean", mean), ("worst_year", every)):
        shape = {n: np.full(len(state["power_peak"]), core[n]) for n in ("salt_fraction", "diameter", "pitch", "enrichment")}
        out = assess(shape, state, limits)["graphite_temperature"]
        found[name] = float((out + temperature_margin(shape, state, limits)).max())
    return found


def layout(name: str) -> dict:
    warnings.simplefilter("ignore", SaltRangeWarning)
    case = CASES[name]
    choices, limits = changed(case)
    found = integral.work_out(choices)
    checks = found["checks"]
    peaks = {}
    for key, more in (("rough", ROUGH), ("hot_day", HOT_DAY)):
        merged = case | more
        if "air.stacks" in case:
            merged["air.stacks"] = case["air.stacks"] - 1
        peaks[key] = integral.work_out(changed(merged)[0])["checks"]
    hot = graphite(limits)
    built = ("wall_needed", "concrete_wall", "concrete_deck")
    spare = max(checks[k][0] / checks[k][1] for k in built)
    limit = limits["graphite_temperature_limit"]
    others = [k for k, (value, most) in checks.items() if value > most]
    return {
        "graphite_operation": hot["mean"], "graphite_worst_year": hot["worst_year"],
        "graphite_without_power": checks["graphite_without_power"][0],
        "graphite_rough": peaks["rough"]["graphite_without_power"][0], "tank_rough": peaks["rough"]["tank_temperature"][0],
        "gas_cold": checks["concrete_warm"][0], "gas_hot_day": peaks["hot_day"]["concrete_warm"][0],
        "wall_needed_mm": 1e3 * checks["wall_needed"][0], "wall_mm": 1e3 * checks["wall_needed"][1],
        "concrete_wall": checks["concrete_wall"][0], "concrete_deck": checks["concrete_deck"][0], "largest_share": spare,
        "salt_outside": found["outside"], "pump_head": found["pump_head"], "pump_power_kW": found["pump_power"] / 1e3,
        "tube_drop_kPa": checks["tube_drop"][0] / 1e3, "coolant_drop_kPa": checks["coolant_drop"][0] / 1e3,
        "tube_length": found["coil"].length, "tubes": found["coil"].tubes, "return_speed": checks["return_speed"][0],
        "steel_t": found["masses"]["steel"] / 1e3, "heat_loss_MW": found["air"]["heat"] / 1e6,
        "R1": hot["mean"] <= limit - 10, "R2": spare <= SPARE, "R3": peaks["rough"]["graphite_without_power"][0] <= limit,
        "R4": peaks["hot_day"]["concrete_warm"][0] <= choices["concrete"]["temperature_limit"], "R7": not others, "failed": others,
    }


# plant in time: options of the model, coastdown s, delay of the steam s, time of its fall s, pumps that stop
PLANT = {
    "one_pump": ({}, None, None, 30.0, [0.0, 1.0, 1.0]),
    "one_pump_check_valves": ({"check_valves": True}, None, None, 30.0, [0.0, 1.0, 1.0]),
    "fast_coast": ({"coast_time": 2.5}, None, 20.0, 30.0, 0.0),
    "fast_coast_steam_10_s": ({"coast_time": 2.5}, None, 10.0, 30.0, 0.0),
    "fast_coast_steam_15_s": ({"coast_time": 2.5}, None, 15.0, 30.0, 0.0),
    "fast_coast_steam_falls_in_10_s": ({"coast_time": 2.5}, None, 20.0, 10.0, 0.0),
    "coast_5_s": ({"coast_time": 5.0}, None, 20.0, 30.0, 0.0),
    "coast_10_s": ({}, None, 20.0, 30.0, 0.0),
    "fast_coast_outlet_10_K_lower": ({"coast_time": 2.5}, {"outlet_temperature": 939.8}, 20.0, 30.0, 0.0),
    "fast_coast_outlet_10_K_lower_steam_10_s": ({"coast_time": 2.5}, {"outlet_temperature": 939.8}, 10.0, 30.0, 0.0),
    "one_pump_check_valves_outlet_10_K_lower": ({"check_valves": True}, {"outlet_temperature": 939.8}, None, 30.0, [0.0, 1.0, 1.0]),
}


def plant(name: str) -> dict:
    warnings.simplefilter("ignore", SaltRangeWarning)
    options, case, delay, fall, pumps = PLANT[name]
    with_choices(changed(case or {})[0])
    thermal = integral_plant.integral_thermal(freezing=True, **options)
    run = integral_plant.integral_plant(thermal)
    start = run.fields["mass_flow_rate"].values[0]
    low, high, hot = math.inf, 0.0, 0.0
    end = 160 if delay is not None else 120
    while run.time < end:
        now = run.time + 0.5
        steam = 1.0 if delay is None else 1 - 0.95 * min(max(now - delay, 0) / fall, 1)
        run.step(0.5, inserted_reactivity=0.0, pump_drive=pumps, coolant_drive=1.0, sink_fraction=steam)
        fuel = run.fields["fuel_temperature"].values
        low, high = min(low, fuel.min()), max(high, fuel.max())
        hot = max(hot, run.fields["graphite_temperature"].values.max())
    liquidus = thermal.fuel.salt.liquidus
    share = run.fields["mass_flow_rate"].values[0] / start
    row = {"lowest_fuel": low, "above_liquidus": low - liquidus, "highest_fuel": high, "highest_graphite": hot,
           "final_flow_share": share, "final_power_MW": run.fields["power"].values[0] / 1e6}
    return row | ({"R6": low >= liquidus + 10} if delay is not None else {"R5": share >= 0.8})


def cores() -> list[str]:
    """Cores with 10 K more room, on the fits to the OpenMC samples: another way to meet R1."""
    for folder in ("minor_smr_optimisation", "minor_smr_burnup"):
        sys.path.insert(0, str(HERE.parent / folder))
    from cores import cores as search
    from run import Neutronics
    from sample import load_samples

    fits, lines = Neutronics(load_samples()), []
    base = LIMITS | {"loop_volume": integral.work_out(changed({})[0])["outside"]}
    for name, limits in (("as_now", base), ("graphite_10_K_cooler", base | {"graphite_temperature_limit": base["graphite_temperature_limit"] - 10}),
                         ("outlet_10_K_lower", base | {"outlet_temperature": 939.8, "graphite_temperature_limit": base["graphite_temperature_limit"] - 10})):
        chosen, count = search(fits, limits)
        for kind, row in chosen.items():
            lines += [f"[core.{name}.{kind}]", f"designs_within_limits = {count}",
                      *(f"{k} = {row[k]:.4g}" for k in ("salt_fraction", "diameter", "pitch", "enrichment", "channel_diameter", "velocity", "salt_volume",
                                                        "u235_mass", "graphite_life", "graphite_temperature", "temperature_margin", "salt_coefficient"))]
    return lines


def text(value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value)).lower()
    return f"{value:.5g}" if isinstance(value, float) else str(value).replace("'", '"')


def main():
    lines = ["# Written by review.py. K, m, m3, targets R1 to R7 of docs/design/design-review.md."]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "6"))) as pool:
        moving = pool.map(plant, PLANT)
        for name, row in zip(CASES, pool.map(layout, CASES), strict=True):
            lines += [f'[layout."{name}"]', *(f"{k} = {text(v)}" for k, v in row.items())]
        for name, row in zip(PLANT, moving, strict=True):
            lines += [f"[plant.{name}]", *(f"{k} = {text(v)}" for k, v in row.items())]
    lines += cores()
    (HERE / "review.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
