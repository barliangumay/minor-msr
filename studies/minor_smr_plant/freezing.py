"""Events of `run.py` that reach a freezing point, with the latent heat of the salts counted.

Writes freezing.toml: for each event the run without (`plain`) and with freezing (`frozen`), and for
both fuel pumps also with half the cells and steps (`finer`).

    PYTHONPATH=. uv run python studies/minor_smr_plant/freezing.py
"""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from run import one

CASES = ("fuel_pumps", "fuel_pumps_scram", "one_fuel_pump", "one_fuel_pump_check_valve",
         "coolant_pumps", "fuel_pumps_runback_after_40", "fuel_pumps_runback_after_40_coast_1p7",
         "fuel_pumps_lift_10")


def main():
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "6"))) as pool:
        jobs = {(name, kind): pool.submit(one, name, freezing=kind == "frozen")
                for name in CASES for kind in ("plain", "frozen")}
        jobs["fuel_pumps", "finer"] = pool.submit(one, "fuel_pumps", 2.0, 0.5, True)
        lines = ["# Written by freezing.py. K, MW, s; shares of solid salt in the worst cell."]
        for (name, kind), job in jobs.items():
            row = job.result()[0]
            print(name, kind, {k: round(float(v), 3) for k, v in row.items()}, flush=True)
            lines += [f"\n[{name}.{kind}]", *(f"{k} = {v:.6g}" for k, v in row.items())]
    Path(__file__).with_name("freezing.toml").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
