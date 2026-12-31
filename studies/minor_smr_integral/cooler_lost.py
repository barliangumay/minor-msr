"""One gas cooler lost at full power: larger coolers, a fourth one, and how fast the concrete warms up. Writes cooler_lost.toml.

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/cooler_lost.py       a minute; needs OpenMC, which offgas.py loads

Both streams of gas mix before the coolers, as in without_power.py. The gas passes a flat wall of concrete with nothing in
between; the insulation of the drawing would slow this down. Targets P4 and P5: docs/design/design-review.md, twenty-fourth round.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import solve_banded  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from offgas import tank_walls  # noqa: E402
from without_power import read  # noqa: E402

from minor.design.integral import NITROGEN, build_cooler, load_choices, work_out  # noqa: E402

CONDUCTS, HOLDS = 2.5, 3500.0 * 900.0  # W/(m K); J/(m^3 K), heavy concrete, assumed
CHANNELS = (240, 300, 360, 420, 480, 540)


THREE = load_choices()
THREE["air"]["stacks"] = 3  # the design had three coolers when this was asked


def mixed(coolers: int, choices: dict = THREE) -> tuple[float, float]:
    """K and kg/s of the gas on its way to `coolers` coolers of today's size, at full power."""
    found = read("offgas")
    tank, vessel = tank_walls(max(found[f"heat_{f}"]["tank"] for f in ("U235", "Pu239")), coolers), work_out(choices)["air"]
    flow = tank["gas_flow"] + vessel["flow"]
    return (tank["gas_flow"] * tank["gas_outlet"] + vessel["flow"] * vessel["outlet"]) / flow, flow


def warm_up(film: float, before: float, after: float, thick: float, end: float = 30 * 86400.0, cells: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """s and K of the surface when the gas goes from `before` to `after` K at once. The far side lets no heat out."""
    edges = thick * (np.linspace(0, 1, cells + 1)) ** 2  # thin cells at the surface
    size, middle = np.diff(edges), (edges[1:] + edges[:-1]) / 2
    between = CONDUCTS / np.diff(middle)
    first = 1 / (1 / film + middle[0] / CONDUCTS)
    times = np.concatenate([[0.0], np.geomspace(1.0, end, 1500)])
    x, seen = np.full(cells, before), [before]
    for step in np.diff(times):
        store = HOLDS * size / step
        bands = np.zeros((3, cells))
        bands[0, 1:], bands[2, :-1] = -between, -between
        bands[1] = store + np.append(between, 0) + np.insert(between, 0, first)
        right = store * x
        right[0] += first * after
        x = solve_banded((1, 1), bands, right)
        seen.append(after - (after - x[0]) * first / film)
    return times, np.array(seen)


def main():
    choices, built = THREE, work_out(THREE)
    limit, out = choices["concrete"]["temperature_limit"], {}
    streams = {n: mixed(n) for n in (2, 3)}
    for channels in CHANNELS:
        part = choices | {"cooler": choices["cooler"] | {"channels": channels}}
        row = {"plate_over_today": channels / 240}
        for working in (3, 2):
            hot, flow = streams[working]
            row[f"gas_with_{working}"] = build_cooler(part | {"air": choices["air"] | {"stacks": working}}).cool(hot, flow)["gas_outlet"]
        out[f"channels_{channels}"] = row
    air, cold = choices["air"], built["air"]["inlet"]
    round_the_baffle = built["air"]["flow"] / (np.pi * 2 * (built["size"]["inner"] + 1.0) * air["downcomer"])
    today = out["channels_240"]
    reynolds = round_the_baffle * 2 * air["downcomer"] / NITROGEN.mu(350.0)
    film = 0.023 * reynolds**0.8 * 0.7**0.4 * NITROGEN.k(350.0) / 2 / air["downcomer"]
    for name, h in (("film", film), ("twice_the_film", 2 * film)):
        times, seen = warm_up(h, today["gas_with_3"], today["gas_with_2"], choices["concrete"]["wall"])
        out[f"concrete_{name}"] = {"film": h, "gas_before": today["gas_with_3"], "gas_after": today["gas_with_2"], "hours_to_the_limit": float(np.interp(limit, seen, times)) / 3600,
                                   **{f"surface_after_{t:g}_h": float(np.interp(3600 * t, times, seen)) for t in (1, 8, 24, 72, 168, 720)}}
    out["inlet_of_the_vessel_alone"] = {"gas": cold}
    lines = ["# Written by cooler_lost.py. K, W/(m^2 K)."]
    for name, row in out.items():
        lines += [f"\n[{name}]", *(f"{k} = {float(v):.5g}" for k, v in row.items())]
    (HERE / "cooler_lost.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(line for line in lines if line))


if __name__ == "__main__":
    main()
