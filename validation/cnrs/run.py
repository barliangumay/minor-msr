"""Run CNRS benchmark steps 0.1 to 0.3 and write results.toml next to this file.

See README.md. The solvers are those of MINOR; no parameter is adjusted to the reference.
"""

from pathlib import Path

import numpy as np
from compare import distance, read_profile

from minor.core.grid import Grid
from minor.data.cnrs import load_cnrs
from minor.neutronics.diffusion import solve_eigen
from minor.thermal.cavity_flow import solve_flow
from minor.thermal.transport_2d import solve_transport

HERE = Path(__file__).parent
POWER = 1e9  # W, for a depth of 1 m
LID_VELOCITY = 0.5  # m/s
HEAT_TRANSFER = 1e6  # W/m^3/K, to a sink at the reference temperature


def solve(cells: int):
    data = load_cnrs()
    grid = Grid(cells, cells, data.length, data.length)
    flow = solve_flow(grid, data.viscosity, LID_VELOCITY)

    total_beta = data.beta.sum()
    chi = (1 - total_beta) * data.chi_prompt + total_beta * data.chi_delayed
    eigen = solve_eigen(
        grid, data.diffusion, data.total - np.diag(data.scatter), data.scatter,
        data.nu * data.fission, chi,
    )
    fissions = np.tensordot(data.fission, eigen.flux, axes=1)  # 1/m^3/s
    fissions *= POWER / (data.energy_per_fission * (fissions * grid.volumes).sum())

    sink = HEAT_TRANSFER / data.heat_capacity
    temperature = solve_transport(
        grid, flow.u, flow.v, data.viscosity / data.prandtl, sink,
        data.energy_per_fission * fissions / data.heat_capacity
        + sink * data.reference_temperature,
    )
    return data, grid, flow, eigen, fissions, temperature


def _with_walls(centres, values, length, first, last):
    return np.concatenate([[0.0], centres, [length]]), np.concatenate([[first], values, [last]])


def profiles(data, grid, flow, fissions, temperature) -> dict:
    """MINOR along AA' (y = half) and BB' (x = half), with the values on the walls.

    Needs an even number of cells, so that a face lies on each centreline.
    """
    if grid.nx % 2 or grid.ny % 2:
        raise ValueError(f"profiles need an even number of cells, got {grid.nx} x {grid.ny}")
    i, j = grid.nx // 2, grid.ny // 2
    length = data.length

    def middle(field, axis):  # mean of the two cells beside a centreline
        half = field.shape[axis] // 2
        return field.take([half - 1, half], axis=axis).mean(axis=axis)

    result = {
        "ux_BB": _with_walls(grid.y, flow.u[:, i], length, 0.0, LID_VELOCITY),
        "uy_AA": _with_walls(grid.x, flow.v[j], length, 0.0, 0.0),
        "ux_AA": (np.arange(grid.nx + 1) * grid.dx, middle(flow.u, 0)),
        "uy_BB": (np.arange(grid.ny + 1) * grid.dy, middle(flow.v, 1)),
    }
    line = middle(fissions, 0)
    # outward current = flux / 2 gives the flux on the wall; the mean D of the groups is enough
    # for the sum of the groups, as this value is used within half a cell of the wall only
    wall = 1 / (1 + grid.dx / (4 * data.diffusion.mean()))
    result["fiss_dens_AA"] = _with_walls(grid.x, line, length, wall * line[0], wall * line[-1])
    for name, values, centres in (
        ("T_AA", middle(temperature, 0), grid.x),
        ("T_BB", middle(temperature, 1), grid.y),
    ):
        result[name] = _with_walls(centres, values, length, values[0], values[-1])  # adiabatic
    return result


def run(cells: int = 200) -> dict:
    data, grid, flow, eigen, fissions, temperature = solve(cells)
    result = {"cells": cells, "reactivity_pcm": float((eigen.k - 1) / eigen.k * 1e5)}
    steps = {"ux": "Step01", "uy": "Step01", "fiss": "Step02", "T": "Step03"}
    for name, (ours_x, ours) in profiles(data, grid, flow, fissions, temperature).items():
        x, reference = read_profile(HERE / "reference" / steps[name.split("_")[0]] / name)
        result[name] = distance(x, ours_x, ours, reference, tuple(reference))  # every code
    return result


def main():
    result = run()
    lines = [
        "# Written by run.py. Profiles are [distance of MINOR, largest distance of a code] from",
        "# the mean of the codes, relative to the largest value of that mean.",
    ]
    for name, value in result.items():
        if isinstance(value, tuple):
            value = f"[{value[0]:.3e}, {value[1]:.3e}]"
        elif isinstance(value, float):
            value = f"{value:.1f}"
        lines.append(f"{name} = {value}")
    (HERE / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
