"""Run CNRS benchmark steps 1.1 to 1.4 and write results_coupled.toml next to this file.

Steps 1.1 to 1.3 use 200 x 200 cells; the 30 cases of step 1.4 use 100 x 100. About an hour.
"""

import tomllib
from pathlib import Path

import numpy as np
from compare import distance, read_profile
from run import LID_VELOCITY, POWER, _with_walls, solve

from minor.core.grid import Grid
from minor.coupling.cavity import solve_coupled
from minor.data.cnrs import load_cnrs

HERE = Path(__file__).parent
TABLE = tomllib.loads((HERE / "reference" / "table15.toml").read_text(encoding="utf-8"))
POWERS = (0.2, 0.4, 0.6, 0.8, 1.0)  # GW
LIDS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)  # m/s
# reactivity change: lowest and highest of the participating codes (tables 10, 12 and 14)
BANDS = {"1.1": (-63.0, -60.7), "1.2": (-1161.0, -1122.0), "1.3": (-1227.0, -1184.4)}


def rho(k):
    return (k - 1) / k * 1e5


def band_1_4(lid: float, power: float):
    values = [TABLE[code][LIDS.index(lid)][POWERS.index(power)] for code in TABLE]
    return min(values), max(values)


def _lines(data, grid, field, walls=None):
    """`field` along AA' and BB' with the values on the walls (the cell values if not given)."""
    half_y, half_x = grid.ny // 2, grid.nx // 2
    lines = []
    for values, centres in (
        (field[half_y - 1 : half_y + 1].mean(axis=0), grid.x),
        (field[:, half_x - 1 : half_x + 1].mean(axis=1), grid.y),
    ):
        first, last = (values[0], values[-1]) if walls is None else walls(values)
        lines.append(_with_walls(centres, values, data.length, first, last))
    return lines


def _compare(result, folder, name, ours):
    x, reference = read_profile(HERE / "reference" / folder / name)
    result[f"{folder}_{name}"] = distance(x, *ours, reference, tuple(reference))


def steps(cells: int = 200) -> dict:
    data = load_cnrs()
    _, grid, lid_flow, eigen, static_fissions, _ = solve(cells)
    static = rho(eigen.k)

    def vacuum(values):  # flux on the wall from the cell beside it, as in run.py
        factor = 1 / (1 + grid.dx / (4 * data.diffusion.mean()))
        return factor * values[0], factor * values[-1]

    result = {"cells": cells}
    one = solve_coupled(grid, data, POWER, LID_VELOCITY, feedback=False, buoyancy=False)
    two = solve_coupled(grid, data, POWER, LID_VELOCITY, buoyancy=False)
    three = solve_coupled(grid, data, POWER, 0.0)
    result["rho_1.1"] = rho(one.k) - static
    result["rho_1.2"] = rho(two.k) - rho(one.k)
    result["rho_1.3"] = rho(three.k) - static

    for name, ours in zip(("DNP_AA", "DNP_BB"), _lines(data, grid, one.delayed_source),
                          strict=True):
        _compare(result, "Step11", name, ours)
    change = _lines(data, grid, two.fissions - static_fissions, vacuum)
    for name, ours in zip(("delta_fiss_dens_AA", "delta_fiss_dens_BB"), change, strict=True):
        _compare(result, "Step12", name, ours)
    for folder, solved in (("Step12", two), ("Step13", three)):
        for name, ours in zip(("T_AA", "T_BB"), _lines(data, grid, solved.temperature),
                              strict=True):
            _compare(result, folder, name, ours)
    for name, ours in zip(("DNP_AA", "DNP_BB"), _lines(data, grid, three.delayed_source),
                          strict=True):
        _compare(result, "Step13", name, ours)

    u, v = three.flow.u, three.flow.v
    half = grid.ny // 2
    faces = np.arange(grid.nx + 1) * grid.dx
    _compare(result, "Step13", "uy_AA", _with_walls(grid.x, v[half], data.length, 0.0, 0.0))
    _compare(result, "Step13", "ux_AA", (faces, u[half - 1 : half + 1].mean(axis=0)))
    _compare(result, "Step13", "uy_BB", (faces, v[:, half - 1 : half + 1].mean(axis=1)))
    return result


def table(cells: int = 100) -> dict:
    """Reactivity change of step 1.4 for every lid velocity and power."""
    data = load_cnrs()
    grid = Grid(cells, cells, data.length, data.length)
    _, _, _, eigen, _, _ = solve(cells)
    static = rho(eigen.k)
    result = {}
    for lid in LIDS:
        temperature = None
        for power in POWERS:
            solved = solve_coupled(grid, data, power * 1e9, lid, temperature=temperature)
            temperature = solved.temperature
            result[lid, power] = rho(solved.k) - static
            print(f"lid {lid} m/s, {power} GW: {result[lid, power]:.1f} pcm", flush=True)
    return result


def main():
    result = steps()
    lines = [
        "# Written by run_coupled.py. Profiles: [distance of MINOR, largest distance of a code].",
        "# rho_*: reactivity change in pcm.",
    ]
    for name, value in result.items():
        if isinstance(value, tuple):
            value = f"[{value[0]:.3e}, {value[1]:.3e}]"
        elif isinstance(value, float):
            value = f"{value:.1f}"
        lines.append(f'"{name}" = {value}')
    print("\n".join(lines), flush=True)
    cases = table()
    lines += [
        "",
        "# step 1.4 on 100 x 100 cells: rows lid 0 to 0.5 m/s, columns power 0.2 to 1.0 GW",
        "table_1_4 = [",
        *[f"  [{', '.join(f'{cases[lid, p]:.1f}' for p in POWERS)}]," for lid in LIDS],
        "]",
    ]
    (HERE / "results_coupled.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
