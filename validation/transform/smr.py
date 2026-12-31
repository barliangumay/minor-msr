"""MINOR-SMR with TRANSFORM beside L1. Writes results_smr.toml and curves_smr.npz.

    PYTHONPATH=. uv run python validation/transform/smr.py [model ...]

One compilation serves all cases of a model. WORKERS models at a time, two if not set: each takes up
to 3 GB of memory, or 4.5 GB with three times the cells (`finest`, `later`: set MEMORY=4500m and
WORKERS=1). The values of L1 are in studies/minor_smr_plant.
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
from minor.coupling.plant import first_guess
from minor.data.salt import SaltRangeWarning, load_salt
from minor.design.plant import smr_kinetics, smr_thermal
from minor.design.reference import load_design
from minor.design.smr import load_limits
from minor.species.decay_heat import DecayHeat

HERE = Path(__file__).parent
STUDY = HERE.parents[1] / "studies/minor_smr_plant"
MEMORY = os.environ.get("MEMORY", "3g")  # of one model; twice the cells need 4g
FOLDER = os.environ.get("FOLDER")
END, LATER, SETTLE = 900.0, 1800.0, 1500.0
LIQUIDUS = {"fuel": load_salt("msre_fuel").liquidus, "coolant": load_salt("nabf4_naf_coolant").liquidus}
# the disturbances of studies/minor_smr_plant/run.py
DISTURBANCES = {
    "pump": "1 - pumps_off",
    "sink": "1 + (sink_end - 1)*min(t/sink_time, 1)",
    "reactivity": "scram*min(max(t - 1, 0)/2, 1)",
}
QUIET = {"pumps_off": 0.0, "sink_end": 1.0, "sink_time": 30.0, "scram": 0.0}
CASES = {
    "nothing": {},
    "fuel_pumps": {"pumps_off": 1.0},
    "fuel_pumps_scram": {"pumps_off": 1.0, "scram": -0.03},
    "fuel_pumps_runback": {"pumps_off": 1.0, "sink_end": 0.05},
    "heat_sink": {"sink_end": 0.0, "sink_time": 1e-3},
}
MODELS = {
    "base": {},
    "fine": {"refine": 2.0},
    "finest": {"refine": 3.0},
    "solver": {"solver": "esdirk3"},
    "no_weights": {"weights": "none"},
    "l1_base": {"laws": "l1"},
    "l1_fine": {"laws": "l1", "refine": 2.0},
    "l1_finest": {"laws": "l1", "refine": 3.0},
}


def diameters() -> dict:
    design = load_design()
    core = design["core"]
    channel = 2 * core["pitch"] / 100 * math.sqrt(core["salt_fraction"] / math.pi)
    line = design["coolant_loop"]["pipe_diameter"]
    return {"core": channel, "coolant_hot": line, "coolant_cold": line}


def results(refine: float = 1.0, solver: str = "sdirk2", tolerance: float = 1e-5,
            stop: float = END, cases: dict = CASES, **options) -> dict:
    thermal = smr_thermal(refine=refine)
    power = load_limits()["thermal_power"]
    kinetics = smr_kinetics(thermal)
    fields = first_guess(thermal, power)
    start = thermal.solve_steady({"power": fields["power"]})[0] | {
        "precursors": kinetics.solve_steady(fields)[0]["precursors"]}
    text = model(thermal, kinetics, start, DISTURBANCES, diameters=diameters(), settle=SETTLE,
                 decay=DecayHeat(mesh=thermal.core_mesh), parameters=QUIET, **options)
    return run(text, stop=stop, settle=SETTLE, step=0.5, tolerance=tolerance, solver=solver, cases=cases,
               cpus=int(os.environ.get("CPUS", "3")), timeout=3000, folder=FOLDER, memory=MEMORY)


def later() -> dict:
    """Both fuel pumps stop, followed for longer: the power comes back once cold salt has arrived, and
    900 s end in the middle of that. Both codes."""
    sys.path.insert(0, str(STUDY))
    import run as study

    study.END = LATER
    l1 = study.one("fuel_pumps")[0]
    found = results(refine=3.0, stop=LATER, cases={"fuel_pumps": CASES["fuel_pumps"]})["fuel_pumps"]
    return {"l1": {k: l1[k] for k in ("highest_fuel", "at", "final_fission_power")},
            "transform": {k: v for k, v in summary(found).items() if k in ("highest_fuel", "at", "final_power")}}


def summary(found: dict) -> dict:
    after = found["t"] >= 0
    top = int(np.argmax(np.where(after, found["hottest_fuel"], 0)))
    freezing = {}
    for name, liquidus in LIQUIDUS.items():  # the models let the salt flow on
        below = after & (found[f"coldest_{name}"] < liquidus)
        freezing[f"{name}_freezes_at"] = found["t"][below.argmax()] if below.any() else math.inf
    return freezing | {"highest_fuel": found["hottest_fuel"][top], "at": found["t"][top],
            "highest_power": found["power"][after].max() / 1e6,
            "highest_graphite": found["hottest_graphite"][after].max(),
            "lowest_fuel": found["coldest_fuel"][after].min(),
            "lowest_coolant": found["coldest_coolant"][after].min(),
            "final_power": found["power"][-1] / 1e6, "final_flow": found["flow"][-1],
            "final_core_inlet": found["core_inlet"][-1], "final_core_outlet": found["core_outlet"][-1]}


def settled(found: dict) -> dict:
    at = int(np.argmin(np.abs(found["t"])))
    names = ("flow", "coolant_flow", "core_inlet", "core_outlet", "hottest_coolant", "coldest_coolant",
             "hottest_graphite", "loss")
    return {k: found[k][at] for k in names} | {
        "decay_power": found["decay_power"][at] / 1e6, "rods": found["rods"][at],
        "power_drift": abs(found["power"][-1] / found["power"][at] - 1)}


def main():
    names = sys.argv[1:] or [*MODELS, "later"]
    path = HERE / "results_smr.toml"
    kept = tomllib.loads(path.read_text()) if path.exists() else {}
    curves = {}
    warnings.simplefilter("ignore", SaltRangeWarning)
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "2"))) as pool:
        chosen = [n for n in names if n != "later"]
        for name, found in zip(chosen, pool.map(lambda n: results(**MODELS[n]), chosen), strict=True):
            kept[name] = {"steady": settled(found["nothing"])} | {
                case: summary(found[case]) for case in CASES if case != "nothing"}
            print(name, kept[name], flush=True)
            if name in ("base", "finest", "l1_finest"):
                columns = ("t", "power", "decay_power", "flow", "core_inlet", "core_outlet", "hottest_fuel",
                           "coldest_fuel", "hottest_graphite", "coldest_coolant")
                for case, values in found.items():
                    keep = values["t"] >= -10
                    curves[f"{name}_{case}"] = np.array([values[c][keep] for c in columns], np.float32).T
    if "later" in names:
        kept["later"] = later()
        print(kept["later"], flush=True)
    lines = ["# Written by smr.py. K, MW, s, kg/s; the loss of delayed neutrons and the rods as a fraction."]
    for name in [*MODELS, "later"]:
        for case, values in kept.get(name, {}).items():
            lines += [f"\n[{name}.{case}]", *(f"{k} = {v:.6g}" for k, v in values.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if curves:  # those of the other models stay
        stored = HERE / "curves_smr.npz"
        old = dict(np.load(stored)) if stored.exists() else {}
        np.savez_compressed(stored, **(old | curves))


if __name__ == "__main__":
    main()
