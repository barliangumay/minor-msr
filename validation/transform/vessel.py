"""MINOR-SMR in one vessel with TRANSFORM beside L1, salt of 30 years. Writes results_vessel.toml.

    PYTHONPATH=. uv run python validation/transform/vessel.py [model ...]

The cases are those of studies/minor_smr_integral/old_salt.py with the rules for operation; there L1 gets the same events.
Targets T1 to T4: docs/design/design-review.md, thirty-sixth round. WORKERS and MEMORY as in smr.py.

Riser, pipes and the gap at the wall are made of parts with several widths. Their listed pressure drops go to TRANSFORM as
loss coefficients; in the core, the tubes and the coolant pipes its own law of wall friction is used.
"""

import os
import sys
import tomllib
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "studies/minor_smr_integral")]
import old_salt  # noqa: E402
from smr import diameters, settled, summary  # noqa: E402

from minor.adapters.transform import model, run  # noqa: E402
from minor.coupling.plant import first_guess  # noqa: E402
from minor.data.salt import SaltRangeWarning  # noqa: E402
from minor.design.integral_plant import integral_plant, integral_thermal  # noqa: E402
from minor.design.plant import smr_kinetics  # noqa: E402
from minor.design.smr import load_limits  # noqa: E402
from minor.species.decay_heat import DecayHeat  # noqa: E402

AGE, STOP, SETTLE = 30, old_salt.LAST, 1500.0
MIXED = ("riser", "returns")  # listed drops, no friction of the library: 10 m wide as far as that law can see
DISTURBANCES = {
    "pump": "1 - pumps_off",
    "sink": "1 - (1 - sink_left)*min(max(t - cut_at, 0)/30, 1)",
    "reactivity": f"rods*min(max(t - {old_salt.PUMP_SHUTDOWN:g}, 0)/{old_salt.RODS_IN:g}, 1)",
}
QUIET = {"pumps_off": 0.0, "sink_left": 1.0, "cut_at": 0.0, "rods": 0.0}
CASES = {
    "nothing": {},
    "fuel_pumps_stop": {"pumps_off": 1.0, "sink_left": old_salt.LEFT, "cut_at": old_salt.CUTBACK},
    "fuel_pumps_stop_rods": {"pumps_off": 1.0, "sink_left": old_salt.LEFT, "cut_at": old_salt.CUTBACK, "rods": old_salt.RODS},
    "steam_lost_rods": {"sink_left": 0.0, "rods": old_salt.RODS},
}
MODELS = {"base": {}, "fine": {"refine": 2.0}, "finer": {"refine": 3.0}, "l1_base": {"laws": "l1"}, "l1_fine": {"laws": "l1", "refine": 2.0}, "l1_finer": {"laws": "l1", "refine": 3.0}}


def text_of(refine: float = 1.0, **options) -> str:
    thermal = integral_thermal(refine=refine)
    kinetics = smr_kinetics(thermal, **old_salt.salt_of(AGE, False, False))
    fields = first_guess(thermal, load_limits()["thermal_power"])
    start = thermal.solve_steady({"power": fields["power"]})[0] | {"precursors": kinetics.solve_steady(fields)[0]["precursors"]}
    fuel = thermal.fuel
    fuel.pipes = [replace(p, losses=tuple((d, replace(loss, law="constant") if p.name in MIXED and loss.law == "pipe" else loss) for d, loss in p.losses))
                  for p in fuel.pipes]
    return model(thermal, kinetics, start, DISTURBANCES, diameters=diameters() | dict.fromkeys(MIXED, 10.0), settle=SETTLE,
                 decay=DecayHeat(mesh=thermal.core_mesh), parameters=QUIET, **options)


def l1() -> dict:
    """The same events in L1, and its steady state."""
    plant = integral_plant(integral_thermal(), old_salt.salt_of(AGE, False, False))
    thermal, fields = plant.modules["thermal"], plant.fields
    fuel = fields["fuel_temperature"].values
    core = thermal.fuel.cells["core"]
    out = {"steady": {"flow": fields["mass_flow_rate"].values[0], "core_inlet": fuel[core.start], "core_outlet": fuel[core.stop - 1],
                      "hottest_coolant": fields["coolant_temperature"].values.max(), "coldest_coolant": fields["coolant_temperature"].values.min()}}
    for name in CASES:
        if name != "nothing":
            found = old_salt.one((name, AGE, False, old_salt.STEP), False)
            out[name] = {"highest_fuel": found["fuel_high"], "highest_graphite": found["graphite_high"], "lowest_fuel": found["fuel_low"],
                         "lowest_coolant": found["coolant_low"], "final_power": found["power_end"]}
    return out


def main():
    warnings.simplefilter("ignore", SaltRangeWarning)
    names = sys.argv[1:] or ["l1", *MODELS]
    path = HERE / "results_vessel.toml"
    kept = tomllib.loads(path.read_text()) if path.exists() else {}

    def one(name):
        found = run(text_of(**MODELS[name]), stop=STOP, settle=SETTLE, step=0.5, tolerance=1e-5, cases=CASES, solver="sdirk2",
                    cpus=int(os.environ.get("CPUS", "3")), timeout=3400, folder=os.environ.get("FOLDER"), memory=os.environ.get("MEMORY", "3g"))
        return {"steady": settled(found["nothing"])} | {c: summary(found[c]) for c in CASES if c != "nothing"}

    if "l1" in names:
        kept["l1"] = l1()
    chosen = [n for n in names if n != "l1"]
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "1"))) as pool:
        for name, found in zip(chosen, pool.map(one, chosen), strict=True):
            kept[name] = found
            print(name, found, flush=True)
    lines = ["# Written by vessel.py. K, MW, s, kg/s; the loss of delayed neutrons and the rods as a fraction."]
    for name in ("l1", *MODELS):
        for case, values in kept.get(name, {}).items():
            lines += [f"\n[{name}.{case}]", *(f"{k} = {float(np.asarray(v)):.6g}" for k, v in values.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
