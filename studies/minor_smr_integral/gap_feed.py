"""Six pipes that feed the gap at the vessel wall, with the graphite in the middle or aside. Writes gap_feed.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/gap_feed.py          a minute

Targets G1 to G3: docs/design/design-review.md, twenty-seventh round.
"""

import math
import tomllib
from pathlib import Path

import numpy as np

from minor.data.salt import load_salt
from minor.design.gap_flow import flow, widths
from minor.design.integral import build, load_choices, load_operation
from minor.thermal.heat_transfer import tube_nusselt

HERE = Path(__file__).parent
ASIDE, STRIPS, ROWS = (0.0, 0.002, 0.005, 0.010), 180, 90  # m; cells round and down


def main():
    built, choices, salt = build(), load_choices(), load_salt("msre_fuel")
    size, cold = built["size"], load_operation()["inlet_temperature"]
    gap, radius, height = size["inner"] - size["reflector"], (size["inner"] + size["reflector"]) / 2, 2 * size["end"]
    density, thick, conducts = salt.density(cold), salt.viscosity(cold), salt.conductivity(cold)
    pipe, count = choices["ducts"]["return_pipe"], int(choices["exchanger"]["modules"])
    leaving = tomllib.loads((HERE / "vessel_wall.toml").read_text(encoding="utf-8"))["metal"]["heat_flux_out"]
    prandtl, lines = thick * salt.heat_capacity(cold) / conducts, ["# Written by gap_feed.py. m, m/s, Pa, K. Flow over the mean round the vessel. turned: a pipe stands at the widest place, or the widest place lies between two."]
    cases = [(a, 0.0, STRIPS, ROWS) for a in ASIDE] + [(0.005, 0.5, STRIPS, ROWS), (0.005, 0.0, 2 * STRIPS, 2 * ROWS)]
    for aside, turned, strips, rows in cases:
        width = widths(strips, gap, aside)
        feeds = [(2 * math.pi * (k + turned) / count, pipe / 2) for k in range(count)]
        found = flow(radius, height, width, feeds, built["flow"] / density, density, thick, rows=rows, feed_width=pipe)
        leaves = found["leaves"] / found["leaves"].mean()
        speed = found["speed"][:, rows // 10:]  # what lies beside and over the pipes hardly moves and is counted apart
        film = np.array([[tube_nusselt(density * u * 2 * b / thick, prandtl) for u in row] for row, b in zip(np.maximum(found["speed"], 1e-3), width, strict=True)]) * conducts / 2 / width[:, None]
        name = f"aside_{1e3 * aside:g}_mm" + ("_turned" if turned else "") + ("_fine" if strips > STRIPS else "")
        lines += [f"\n[{name}]", f"lowest_flow = {leaves.min():.4g}", f"highest_flow = {leaves.max():.4g}", f"pressure = {found['pressure'].max():.5g}", f"slowest = {speed.min():.4g}", f"fastest = {speed.max():.4g}",
                  f"slowest_beside_the_pipes = {found['speed'][:, :rows // 10].min():.3g}", f"coldest_wall = {cold - leaving / film[:, rows // 10:].min():.5g}", f"coldest_wall_beside_the_pipes = {cold - leaving / film.min():.5g}",
                  f"round = {[round(float(x), 3) for x in leaves[::strips // 36]]}"]
    (HERE / "gap_feed.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(line for line in lines if not line.startswith("round")))


if __name__ == "__main__":
    main()
