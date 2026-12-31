"""Heat exchanger, pump and pipes of MINOR-SMR with the least fuel salt. Writes results.toml.

    uv run python studies/minor_smr_circuit/run.py

Every candidate is sized for its duty; those that break a limit are dropped. Takes half a
minute on three cores.
"""

import itertools
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from minor.data.salt import load_salt
from minor.design.circuit import Circuit, Pipe, balance, streams
from minor.design.exchanger import GAP, Exchanger, required_area
from minor.design.layout import fuel_loop, length
from minor.design.reference import HASTELLOY, load_design
from minor.design.smr import load_limits

HERE = Path(__file__).parent
COOLANT = load_design()["coolant"]["salt"]
FILLING = 0.95  # share of the shell that the tube bundle takes; 0.98 in the MSDR
DISK, DOUGHNUT = 19.0 / 26.32, 18.6 / 26.32  # over the shell, MSDR
BENDS = 4  # of one loop, assumed
RANGES = {
    "loops": (1, 2, 3),
    "tube": ((0.009525, 0.000889), (0.0127, 0.0010668)),  # outside and wall: MSDR, MSRE
    "pitch_ratio": (1.25, 1.4, 1.6, 1.8, 2.0),  # 1.25 is the usual least, assumed
    "tube_speed": tuple(np.round(np.arange(1.5, 5.01, 0.25), 2)),  # m/s
    "coolant_cold": (708.15, 728.0, 745.0),
    "coolant_hot": (866.5, 880.0, 894.0),
    "baffle_spacing": (0.15, 0.2, 0.24, 0.285),  # m
}
# The salt volume hardly depends on the number of loops, less than on the assumed length of the
# pipes. Two keep half of the flow when one pump stops.
LOOPS = 2


def allowance(limits: dict) -> float:
    """Area built over area needed by a clean exchanger with all its tubes."""
    return (1 + limits["area_allowance"]) / (1 - limits["fouling_share"]) / (
        1 - limits["plugged_share"])


def pipe_length(core: dict, tube_length: float, shell: float, limits: dict) -> float:
    """Of one loop, as the layout of minor.design.layout runs it."""
    loop = fuel_loop({"core": core, "exchanger": {"tube_length": tube_length, "shell_diameter": shell},
                      "layout": load_design()["layout"]}, limits)
    return length(loop["hot"]) + length(loop["cold"])


def build(choice: dict, core: dict, limits: dict, pipe_factor: float = 1.0) -> Circuit:
    outer, wall = choice["tube"]
    pitch = choice["pitch_ratio"] * outer
    draft = Circuit(choice["loops"], Exchanger(1, outer, wall, pitch, 1.0, 1.0, 1.0, HASTELLOY,
                                               "segmental"),
                    Pipe(1.0, 1.0, 0), COOLANT, choice["coolant_cold"], choice["coolant_hot"])
    fuel, coolant = streams(draft, limits)
    density = fuel.salt.density((fuel.inlet + fuel.outlet) / 2)
    bore = math.pi / 4 * (outer - 2 * wall) ** 2
    tubes = math.ceil(fuel.mass_flow / density / choice["tube_speed"] / bore)
    shell = math.sqrt(tubes * GAP * pitch**2 / FILLING * 4 / math.pi)
    exchanger = Exchanger(tubes, outer, wall, pitch, 1.0, shell, choice["baffle_spacing"],
                          HASTELLOY, "disk_doughnut", DISK * shell, DOUGHNUT * shell)
    needed = required_area(exchanger, fuel, coolant)["area"]
    exchanger = replace(exchanger, length=needed * allowance(limits) / exchanger.area)
    flow = fuel.mass_flow / fuel.salt.density(fuel.inlet)
    diameter = math.sqrt(4 / math.pi * flow / limits["pipe_speed_limit"])
    diameter = math.ceil(diameter * 100) / 100  # whole centimetres
    length = pipe_factor * pipe_length(core, exchanger.length, shell, limits)
    return replace(draft, exchanger=exchanger, pipe=Pipe(diameter, length, BENDS))


def broken(circuit: Circuit, out: dict, limits: dict) -> list[str]:
    """Names of the limits that this circuit breaks."""
    checks = {
        "tube_drop_limit": out["drops"]["exchanger"] <= limits["tube_drop_limit"],
        "coolant_drop_limit": out["coolant_drop"] * limits["coolant_drop_factor"]
        <= limits["coolant_drop_limit"],
        "pump_head_limit": out["pump_head"] <= limits["pump_head_limit"],
        "pipe_speed_limit": out["pipe_speed"] <= limits["pipe_speed_limit"],
        "tube_length_limit": circuit.exchanger.length <= limits["tube_length_limit"],
        "coolant_freeze_margin": circuit.coolant_cold - load_salt(circuit.coolant).liquidus
        >= limits["coolant_freeze_margin"] - 1e-6,
        "baffle_spacing_limit": circuit.exchanger.baffle_spacing
        <= limits["baffle_spacing_limit"] * (1 + 1e-3),
        "area_allowance": out["area"]["built"]
        >= out["area"]["needed_clean"] * allowance(limits) * (1 - 1e-3),  # the design file is rounded
        "coolant_hot_minimum": circuit.coolant_hot >= limits["coolant_hot_minimum"],
    }
    return [name for name, met in checks.items() if not met]


def candidates(limits: dict, core: dict, ranges: dict | None = None) -> list[dict]:
    ranges = ranges or RANGES
    rows = []
    for values in itertools.product(*ranges.values()):
        choice = dict(zip(ranges, values, strict=True))
        circuit = build(choice, core, limits)
        out = balance(circuit, core, limits)
        rows.append({"choice": choice, "circuit": circuit, "balance": out,
                     "broken": broken(circuit, out, limits)})
    return rows


def pick(rows: list[dict]) -> dict:
    """The candidate with the least fuel salt outside the core among those within all limits."""
    good = [row for row in rows if not row["broken"]]
    if not good:
        counts = Counter(name for row in rows for name in row["broken"])
        raise ValueError("no circuit meets all limits; broken by: " + ", ".join(
            f"{name} {n} of {len(rows)}" for name, n in counts.most_common()))
    return min(good, key=lambda row: row["balance"]["salt_volume"]["total"])


def describe(row: dict) -> dict[str, dict]:
    """The parts of the design file."""
    circuit, out = row["circuit"], row["balance"]
    hx = circuit.exchanger
    return {
        "exchanger": {
            "count": circuit.loops, "tubes": hx.tubes, "tube_outer": hx.outer, "tube_wall": hx.wall,
            "tube_pitch": hx.pitch, "tube_length": hx.length, "shell_diameter": hx.shell,
            "baffle_spacing": hx.baffle_spacing, "disk_diameter": hx.disk,
            "doughnut_diameter": hx.doughnut},
        "pump": {"pumps": circuit.loops, "head": out["pump_head"],
                 "loop_flow": out["flows"]["loop"], "shaft_power": out["pump_power"] / circuit.loops},
        "pipes": {"pipe_diameter": circuit.pipe.diameter, "pipe_length": circuit.pipe.length,
                  "bends": circuit.pipe.bends},
        "salt": {"outside_core": out["salt_volume"]["total"]},
    }


def table(name: str, values: dict) -> list[str]:
    return [f"\n[{name}]", *(f"{k} = {v:.5g}" if isinstance(v, float) else f"{k} = {v}"
                             for k, v in values.items())]


def main():
    limits, core = load_limits(), load_design()["core"]
    parts = [RANGES | {"loops": (n,)} for n in RANGES["loops"]]
    with ProcessPoolExecutor(len(parts)) as pool:
        by_loops = dict(zip(RANGES["loops"], pool.map(
            candidates, itertools.repeat(limits), itertools.repeat(core), parts), strict=True))
    rows = [row for few in by_loops.values() for row in few]
    best = pick(by_loops[LOOPS])
    counts = {n: sum(n in row["broken"] for row in rows)
              for n in sorted({n for row in rows for n in row["broken"]})}
    choice = {k: v for k, v in best["choice"].items() if k not in ("tube", "loops")}
    at_end = [k for k, v in choice.items() if v in (RANGES[k][0], RANGES[k][-1])]
    lines = ["# Written by run.py. SI units; salt outside the core without the plenums.",
             f"candidates = {len(rows)}", f"within_limits = {sum(not r['broken'] for r in rows)}",
             f"at_range_end = {at_end}".replace("'", '"')]
    lines += table("broken_limits", counts) + table("choice", {"loops": LOOPS} | {k: float(v) for k, v in choice.items()})
    for part, values in describe(best).items():
        lines += table(f"design.{part}", values)
    out = best["balance"]
    for part in ("temperatures", "flows", "drops", "salt_volume"):
        lines += table(f"balance.{part}", out[part])
    lines += table("balance.other", {k: out[k] for k in ("coolant_drop", "pipe_speed", "pump_power",
                                                         "energy_error")})
    found = required_area(best["circuit"].exchanger, *streams(best["circuit"], limits))
    lines += table("exchanger", {
        "area_built": best["circuit"].exchanger.area, "area_needed_clean": found["area"],
        "allowance": allowance(limits), **{k: found[k] for k in (
            "overall", "lmtd", "tube_coefficient", "shell_coefficient")}})
    # one thing changed at a time, the rest searched again
    for loops, few in by_loops.items():
        if any(not r["broken"] for r in few):
            other = pick(few)
            lines += table(f"by_loops.{loops}", {
                "outside_core": other["balance"]["salt_volume"]["total"],
                "tube_length": other["circuit"].exchanger.length,
                "shell_diameter": other["circuit"].exchanger.shell,
                "pump_head": other["balance"]["pump_head"]})
    for factor in (0.5, 1.5):
        circuit = build(best["choice"], core, limits, factor)
        changed = balance(circuit, core, limits)
        lines += table(f"pipe_length.{'half' if factor < 1 else 'one_and_a_half'}", {
            "outside_core": changed["salt_volume"]["total"], "pump_head": changed["pump_head"],
            "breaks": str(broken(circuit, changed, limits)).replace("'", '"')})
    (HERE / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
