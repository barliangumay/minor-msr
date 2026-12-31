"""Rod worth and power of MINOR-SMR: diffusion, SP3 and multigroup Monte Carlo (step 10c).

Writes rods.toml next to this file. Needs the three tables of `generate_xs.py --rods`:

    PYTHONPATH=. python validation/smr_neutronics/rods.py
"""

from pathlib import Path

import numpy as np
import openmc
from common import LAYERS, RINGS, ROD_RADIUS, design
from compare import multigroup, rows

from minor.core.grid import GradedGrid, halve
from minor.neutronics import smr_rz

OUTPUT = Path(__file__).parent / "rods.toml"
STATES = ("out", "half", "full")
BASE = (70, 140)  # even cells away from the absorber
FINEST = 3e-5  # m, at the surfaces of the rod: the flux inside B4C falls within 0.1 mm


def meshes(table, radius):
    """The mesh, and the same with every cell halved; one for all states."""
    grid = smr_rz.graded_grid(
        table, *BASE, radial_surfaces=[ROD_RADIUS / 100],
        axial_surfaces=[-radius, 0.0, radius], finest=FINEST,
    )
    return grid, GradedGrid(halve(grid.x_edges), halve(grid.y_edges), radial=True)


def main():
    radius = design()["diameter"] / 200  # m
    found = {state: {} for state in STATES}
    tables = {state: smr_rz.load_table(f"minor_smr_rod_{state}_xs") for state in STATES}
    # the deterministic solves first: the Monte Carlo ones take hours
    for state, table in tables.items():
        for name, sp3 in (("diffusion", False), ("sp3", True)):
            values = []
            for grid in meshes(table, radius):
                core = smr_rz.solve(table, sp3=sp3, grid=grid)
                values.append(core.k)
                if len(values) == 1:
                    mesh = smr_rz.power_on_mesh(
                        table, core.power, radius, radius, RINGS, LAYERS, grid=grid
                    )
                print(f"{state} {name} {grid.nx}x{grid.ny}: {core.k:.5f}", flush=True)
            found[state][name] = (values[0], values[1], mesh)
    for state, table in tables.items():
        print(f"multigroup Monte Carlo, rod {state}", flush=True)
        found[state]["continuous_energy"] = (float(table["keff"]), float(table["keff_error"]))
        found[state]["multigroup"] = multigroup(table, radius)

    def worth(state, k_of):
        return (1 / k_of("out") - 1 / k_of(state)) * 1e5

    lines = [
        "# Written by rods.py. One B4C rod on the axis, an assumption of this study.",
        f'openmc_version = "{openmc.__version__}"',
        f"rod_radius_cm = {ROD_RADIUS:.3f}",
    ]
    for state in STATES:
        ce, ce_error = found[state]["continuous_energy"]
        k, error, power, power_error = found[state]["multigroup"]
        lines += [
            f"\n[{state}.continuous_energy]\nkeff = {ce:.5f}\nstandard_error = {ce_error:.5f}",
            f"\n[{state}.multigroup_monte_carlo]\nkeff = {k:.5f}\nstandard_error = {error:.5f}",
            f"largest_power_standard_error = {power_error.max():.4f}",
            f"power = {rows(power)}",
        ]
        for name in ("diffusion", "sp3"):
            fine, halved, mesh = found[state][name]
            lines += [
                f"\n[{state}.{name}]\nkeff = {fine:.5f}",
                f"mesh_halving_pcm = {(halved - fine) * 1e5:.0f}",
                f"difference_pcm = {(fine - k) * 1e5:.0f}",
                f"largest_power_difference = {np.abs(mesh - power).max():.4f}",
                f"power = {rows(mesh)}",
            ]
    for state in STATES[1:]:
        reference = worth(state, lambda s: found[s]["multigroup"][0])
        ce = worth(state, lambda s: found[s]["continuous_energy"][0])
        lines += [f"\n[{state}.worth_pcm]", f"multigroup = {reference:.0f}",
                  f"continuous_energy = {ce:.0f}"]
        for name in ("diffusion", "sp3"):
            value = worth(state, lambda s, name=name: found[s][name][0])
            halved = worth(state, lambda s, name=name: found[s][name][1])
            lines += [
                f"{name} = {value:.0f}",
                f"{name}_difference_percent = {(value / reference - 1) * 100:.2f}",
                f"{name}_mesh_halving_percent = {(halved / value - 1) * 100:.2f}",
            ]
        print("\n".join(lines[-9:]), flush=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
