"""Steam generators, coolant pipes and pumps, and water after a drain. Writes coolant_side.toml. Under a minute.

    PYTHONPATH=. uv run --with iapws python -W ignore studies/minor_smr_integral/coolant_side.py

Water: IAPWS-IF97. Needs offgas.toml. Targets V1 to V6: docs/design/design-review.md, twelfth round.
"""

import math
import tomllib
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from iapws import IAPWS97

from minor.components.network import GRAVITY
from minor.data.salt import load_salt
from minor.design.circuit import pipe_drop, streams
from minor.design.integral import build, load_operation
from minor.design.reference import load_circuit, load_design
from minor.design.smr import load_limits
from minor.design.steam_generator import SteamGenerator, size

HERE = Path(__file__).parent
INCH = 0.0254
MSBR = SteamGenerator(393, 0.5 * INCH, 0.077 * INCH, 0.875 * INCH, 18.25 * INCH, 4.02 * 0.3048, 19.0)
FEED, STEAM, PRESSURE = 644.26, 810.93, 25.0  # K, K, MPa
METALS = 0.4  # share of the noble metals on metal, offgas.py


@lru_cache(maxsize=20000)
def _water(kelvin, h):
    state = IAPWS97(P=PRESSURE, T=kelvin) if h is None else IAPWS97(P=PRESSURE, h=h / 1e3)
    return {"h": 1e3 * state.h, "t": state.T, "rho": state.rho, "mu": state.mu, "k": state.k, "cp": 1e3 * state.cp}


def water(kelvin, h):
    return _water(None if kelvin is None else round(kelvin, 2), None if h is None else round(h, -1))


def feed_after_a_drain() -> dict[str, float]:
    """kg of water boiled away by the metals on the coils in 7 days, fed at 300 K and leaving as steam at 0.5 MPa."""
    found = tomllib.loads((HERE / "offgas.toml").read_text(encoding="utf-8"))
    per = 1e3 * (IAPWS97(P=0.5, x=1).h - IAPWS97(P=0.5, T=300).h)
    times = np.geomspace(270, 7 * 86400, 400)
    out = {"joules_per_kg": per}
    for fissile in ("U235", "Pu239"):
        row = found[f"metals_{fissile}"]
        known = sorted((max(int(k.split("_")[1]), 1), v) for k, v in row.items())
        power = METALS * np.exp(np.interp(np.log(times), np.log([t for t, _ in known]), np.log([w for _, w in known])))
        gone = np.concatenate([[0], np.cumsum((power[1:] + power[:-1]) / 2 * np.diff(times))]) / per
        out |= {f"kg_a_day_{fissile}": float(np.interp(86400, times, gone)), f"kg_7_days_{fissile}": float(gone[-1])}
    return out


def main():
    salt, design = load_salt("nabf4_naf_coolant"), load_design()
    loop = design["coolant_loop"]
    limits = load_operation()
    circuit = load_circuit()
    _, coolant = streams(replace(circuit, loops=1), limits)
    # the MSBR: 121 MW, salt 1150 to 850 F, water 700 to 1000 F
    check = size(MSBR, salt, 3.82e6 * 0.45359 / 3600, 894.26, water, FEED, STEAM, PRESSURE * 1e6, 727.59)
    out = {"msbr": check | {"report_area": 3929 * 0.09290304, "report_heat": 121e6, "report_shell_drop": 61 * 6894.76, "report_tube_drop": 152 * 6894.76}}
    flow = coolant.mass_flow / circuit.loops
    for tubes, shell, spacing in ((393, 18.25, 4.02), (500, 20.6, 4.02), (600, 22.5, 4.02), (600, 22.5, 5.0), (700, 24.3, 5.0)):
        part = replace(MSBR, tubes=tubes, shell=shell * INCH, spacing=spacing * 0.3048)
        out[f"tubes_{tubes}_spacing_{spacing:g}"] = size(part, salt, flow, coolant.outlet, water, FEED, STEAM, PRESSURE * 1e6, coolant.inlet)
    # the report found more area and a larger drop for its own unit; both ratios are put on the units of this plant
    more = out["msbr"]["report_area"] / check["area"]
    drops = out["msbr"]["report_shell_drop"] / check["shell_drop"]
    out["msbr"] |= {"area_ratio": more, "shell_drop_ratio": drops}
    for name in [n for n in out if n.startswith("tubes")]:
        row = out[name]
        out[name] = row | {"area_corrected": row["area"] * more, "length_corrected": row["length"] * more, "salt_volume_corrected": row["salt_volume"] * more,
                           "shell_drop_corrected": row["shell_drop"] * drops * more}
    chosen = out[CHOSEN]
    duty = build()["duty"]
    for bore in (0.25, 0.30, 0.35):
        line = replace(circuit.pipe, diameter=bore, length=loop["pipe_length"])
        middle = (coolant.inlet + coolant.outlet) / 2
        drop = pipe_drop(line, salt, flow, middle, limits["bend_loss"])
        whole = drop + chosen["shell_drop_corrected"] + duty["shell_drop"] * limits["coolant_drop_factor"]
        rho = salt.density(middle)
        out[f"pipe_{1e3 * bore:g}_mm"] = {"speed": flow / rho / line.area, "drop": drop, "pump_pressure": whole, "head": whole / rho / GRAVITY,
                                          "shaft_power": flow / rho * whole / 0.8, "volume_of_a_loop": line.area * line.length + chosen["salt_volume_corrected"]}
    out["water_after_a_drain"] = feed_after_a_drain()
    # a steam tube breaks: water at 25 MPa from both ends into the loop, choked near the speed of sound of dense steam
    steam = IAPWS97(P=PRESSURE, T=750)
    bore = MSBR.inner
    out["steam_tube_breaks"] = {"flow": 2 * 0.6 * math.pi / 4 * bore**2 * math.sqrt(steam.rho * 1e6 * PRESSURE), "steam_at_1_MPa_m3_per_kg": IAPWS97(P=1.0, h=steam.h).v}
    row = out["steam_tube_breaks"]
    row["gas_flow"] = row["flow"] * row["steam_at_1_MPa_m3_per_kg"]
    row["relief_diameter"] = math.sqrt(4 / math.pi * row["flow"] / (0.67 * math.sqrt(1e6 / row["steam_at_1_MPa_m3_per_kg"])))
    lines = ["# Written by coolant_side.py. W, kg, s, m, K, Pa. One loop of two."]
    for name, row in out.items():
        lines += [f"\n[{name}]".replace("4.02", "123_cm").replace("spacing_5", "spacing_152_cm"), *(f"{k} = {v:.5g}" for k, v in row.items())]
    (HERE / "coolant_side.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(line for line in lines if line))
    print(load_limits()["thermal_power"])


CHOSEN = "tubes_600_spacing_5"

if __name__ == "__main__":
    main()
