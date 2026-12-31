"""MSRE with TRANSFORM beside L1 and the measurements. Writes results_msre.toml.

    PYTHONPATH=. uv run python validation/transform/msre.py [case ...]

About ten minutes, nearly all of it compilation. WORKERS models at a time, two if not set: each takes up to 3 GB of memory.
"""

import math
import os
import sys
import tomllib
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from minor.adapters.transform import model, run
from minor.coupling.plant import first_guess, msre_kinetics, msre_thermal, msre_with_coolant
from minor.data.salt import SaltRangeWarning

HERE = Path(__file__).parent
BENCHMARKS = HERE.parents[1] / "minor/data/benchmarks"
CHANNEL = 2 * 0.03048 * 0.01016 / (0.03048 + 0.01016)  # m, 1.2 by 0.4 in: TM-728
RADIATOR = 0.0153924  # m, bore of its tubes
CELLS = 100
MEMORY = os.environ.get("MEMORY", "3g")  # of one model; twice the cells need 4g
FOLDER = os.environ.get("FOLDER")  # keeps the files of one case


def state(thermal, kinetics, flow: float, temperature: float, speed: float) -> dict:
    """Salt and graphite at one temperature, moving at the share `flow` of the design flow."""
    loops = flow * thermal.fuel.design_loops
    carried = kinetics._steady_precursors(thermal.fuel.flows(loops)) * kinetics.power
    return {"temperature": np.full(thermal.size, float(temperature)), "fuel_loops": loops,
            "fuel_speeds": np.array([speed]), "precursors": carried}


def steady(cells=CELLS, tolerance=1e-5, **options):
    thermal = msre_thermal(cells=cells)
    kinetics = msre_kinetics(thermal.fuel, thermal.core)
    fields = first_guess(thermal, kinetics.power)
    start = thermal.solve_steady({"power": fields["power"]})[0] | {
        "precursors": kinetics.solve_steady(fields)[0]["precursors"]}
    found = run(model(thermal, kinetics, start, diameters={"core": CHANNEL}, settle=1500, **options),
                stop=100, settle=1500, step=10, tolerance=tolerance, folder=FOLDER, memory=MEMORY, timeout=3600)
    fine = msre_thermal()  # L1 as the dashboard has it
    l1 = first_guess(fine, kinetics.power)
    salt, core = l1["fuel_temperature"].values, fine.core_cells
    beside = msre_kinetics(fine.fuel, fine.core)
    lost = beside.solve_steady(l1)[1]["reactivity"].values[0] + beside._feedback(l1)
    names = ("flow", "core_inlet", "core_outlet", "exchanger_inlet", "exchanger_outlet", "loss")
    at = int(np.argmin(np.abs(found["t"])))
    out = {name: float(found[name][at]) for name in names}
    hx = fine.fuel.cells["heat_exchanger"]
    beside = {"flow": float(l1["mass_flow_rate"].values[0]), "core_inlet": float(salt[core.start]),
              "core_outlet": float(salt[core.stop - 1]), "exchanger_inlet": float(salt[hx.start - 1]),
              "exchanger_outlet": float(salt[hx.stop - 1]), "loss": float(lost)}
    return {f"{k}": v for k, v in out.items()} | {f"l1_{k}": v for k, v in beside.items()}


def both_loops(cells=CELLS, tolerance=1e-5, **options):
    """10 MW with the coolant loop and the radiator. The exchanger is as built, so the temperature of
    the fuel is a result; it was measured as an overall coefficient."""
    def values(fuel_in, fuel_out, cold, warm, inlet, outlet, flow, coolant):
        ends = fuel_in - warm, fuel_out - cold
        mean = (ends[0] - ends[1]) / math.log(ends[0] / ends[1])
        hx = thermal.joints[0][0].exchanger
        return {"flow": flow, "core_inlet": inlet, "core_outlet": outlet, "exchanger_inlet": fuel_in,
                "exchanger_outlet": fuel_out, "coolant_flow": coolant, "coldest_coolant": cold,
                "hottest_coolant": warm, "coefficient": kinetics.power / mean / hx.area / hx.correction}

    thermal = msre_with_coolant(cells=cells)
    kinetics = msre_kinetics(thermal.fuel, thermal.core)
    fields = first_guess(thermal, kinetics.power)
    start = thermal.solve_steady({"power": fields["power"]})[0] | {
        "precursors": kinetics.solve_steady(fields)[0]["precursors"]}
    found = run(model(thermal, kinetics, start, settle=3000, diameters={"core": CHANNEL, "radiator": RADIATOR},
                    **options),
                stop=100, settle=3000, step=10, tolerance=tolerance, folder=FOLDER, memory=MEMORY, timeout=3600)
    at = int(np.argmin(np.abs(found["t"])))
    out = values(*(float(found[k][at]) for k in (
        "exchanger_inlet", "exchanger_outlet", "coldest_coolant", "hottest_coolant", "core_inlet",
        "core_outlet", "flow", "coolant_flow")))
    thermal = msre_with_coolant()
    l1 = first_guess(thermal, kinetics.power)
    salt, cold, core = l1["fuel_temperature"].values, l1["coolant_temperature"].values, thermal.core_cells
    hx = thermal.fuel.cells["heat_exchanger"]
    beside = values(*map(float, (
        salt[hx.start - 1], salt[hx.stop - 1], cold.min(), cold.max(), salt[core.start], salt[core.stop - 1],
        l1["mass_flow_rate"].values[0], thermal.coolant.pipes[0].design_flow)))
    return out | {f"l1_{k}": v for k, v in beside.items()}


def pump(test: str, cells=CELLS, tolerance=1e-5, **options):
    data = tomllib.loads((BENCHMARKS / "msre_pump.toml").read_text())[test]
    thermal = msre_thermal(cells=cells)
    kinetics = msre_kinetics(thermal.fuel, thermal.core, power=10.0)
    first = data["flow_fraction"][0]
    start = state(thermal, kinetics, first, thermal.guess, 1.0)
    end = data["time"][-1]
    text = model(thermal, kinetics, start, diameters={"core": CHANNEL}, settle=1500, flow="share(t)",
                 inlet=f"{thermal.guess}", hold_power=True,
                 tables={"share": (data["flow_time"], data["flow_fraction"])}, **options)
    found = run(text, stop=end, settle=1500, step=0.5, tolerance=tolerance, folder=FOLDER, memory=MEMORY, timeout=3600)
    computed = np.interp(data["time"], found["t"], found["loss"])
    computed = computed - (computed[0] if test == "startup" else 0.0)
    difference = 1e5 * (computed - np.array(data["reactivity"]))
    return {"mean_error": float(np.mean(np.abs(difference))), "bias": float(np.mean(difference)),
            "computed": (1e5 * computed).tolist()}


def convection(cells=CELLS, solver="sdirk2", **options):
    data = tomllib.loads((BENCHMARKS / "msre_convection.toml").read_text())
    times, inlet = np.array(data["time"]), np.array(data["inlet_temperature"])
    thermal = msre_thermal("msre_u233", cells=cells)
    kinetics = msre_kinetics(thermal.fuel, thermal.core, "msre_u233", power=4100.0)
    settle = 1e5  # the salt goes round in two hours at this power
    text = model(thermal, kinetics, state(thermal, kinetics, 0.004, inlet[0], 0.0), {"pump": "0"},
                 diameters={"core": CHANNEL}, settle=settle, inlet="measured(t)",
                 tables={"measured": (times, inlet)}, **options)
    found = run(text, stop=times[-1], settle=settle, step=50, longest=200, solver=solver, folder=FOLDER, memory=MEMORY, timeout=3600)

    def at(name):
        return np.interp(times, found["t"], found[name])

    power = at("power") / 1e3
    after = found["t"] >= 0
    return {"peak_power": float(found["power"][after].max() / 1e3), "final_power": float(power[-1]),
            "mean_error": float(np.mean(np.abs(power - np.array(data["power"]) / 1e3))),
            "mean_outlet_error": float(np.mean(np.abs(at("exchanger_inlet") - data["outlet_temperature"]))),
            "power": power.tolist(), "outlet": at("exchanger_inlet").tolist(), "flow": at("flow").tolist()}


FINE = {"cells": 2 * CELLS}
CASES = {
    "steady": (steady, {}),
    "both_loops": (both_loops, {}),
    "startup": (pump, {"test": "startup"}),
    "coastdown": (pump, {"test": "coastdown"}),
    "convection": (convection, {}),
    "steady_fine": (steady, FINE),
    "both_loops_fine": (both_loops, FINE),
    "startup_fine": (pump, {"test": "startup"} | FINE),
    "coastdown_fine": (pump, {"test": "coastdown"} | FINE),
    "convection_fine": (convection, FINE),
    "steady_tolerance": (steady, {"tolerance": 1e-6}),
    "convection_solver": (convection, {"solver": "esdirk3"}),
    "both_loops_l1": (both_loops, {"laws": "l1"}),
    "both_loops_l1_fine": (both_loops, {"laws": "l1"} | FINE),
    "startup_no_weights": (pump, {"test": "startup", "weights": "none"}),
    "coastdown_no_weights": (pump, {"test": "coastdown", "weights": "none"}),
    "convection_no_weights": (convection, {"weights": "none"}),
    "convection_constant_losses": (convection, {"constant_losses": True}),
}


def one(name):
    function, options = CASES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SaltRangeWarning)
        try:
            return function(**options)
        except RuntimeError as error:
            return {"failed": str(error)[-300:]}


def main():
    names = sys.argv[1:] or list(CASES)
    path = HERE / "results_msre.toml"
    kept = tomllib.loads(path.read_text()) if path.exists() else {}
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "2"))) as pool:
        for name, found in zip(names, pool.map(one, names), strict=True):
            kept[name] = found
            print(name, {k: v if not isinstance(v, list) else "..." for k, v in found.items()}, flush=True)
            write(path, kept)  # after each: a run takes long


def write(path, kept):
    lines = ["# Written by msre.py. kg/s, K, kW, pcm, W/(m^2 K); loss of delayed neutrons in the steady state",
             "# as a fraction."]
    for name in CASES:
        if name in kept:
            lines.append(f"\n[{name}]")
            for k, v in kept[name].items():
                text = ("[" + ", ".join(f"{x:.6g}" for x in v) + "]" if isinstance(v, list)
                        else repr(v) if isinstance(v, str) else f"{v:.6g}")
                lines.append(f"{k} = {text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
