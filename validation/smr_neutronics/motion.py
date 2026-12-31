"""A moving control rod in MINOR-SMR (step 10g). Writes motion.toml next to this file.

Needs the three rod tables of `generate_xs.py --rods`, no OpenMC:

    PYTHONPATH=. python validation/smr_neutronics/motion.py
"""

import math
from pathlib import Path

import numpy as np
from common import ROD_RADIUS, design

from minor.core.grid import GradedGrid, halve
from minor.data.salt import load_salt
from minor.design.circuit import fuel_flow
from minor.design.smr import load_limits
from minor.neutronics import smr_rz
from minor.neutronics import smr_transient as transient
from minor.neutronics.diffusion import solve_eigen

OUTPUT = Path(__file__).parent / "motion.toml"
BASE, FINEST = (70, 140), 3e-5  # as in rods.py
SALT_OUTSIDE = 4.8784  # m^3 without the plenums, same file
PLENUMS = 2 * 0.2 * 0.5  # m of salt in the two plenums, over the area of the core
STEP = 0.02  # m, the small fast movement of target 4
TRAVEL, DURATION, HOLD = 0.1, 2.0, 10.0  # m, s, s: the movement of target 3


def times(radius: float, salt_fraction: float):
    """(s in the core, s outside it)."""
    area = math.pi * radius**2
    limits = load_limits()
    mean = (limits["inlet_temperature"] + limits["outlet_temperature"]) / 2
    flow = fuel_flow(limits) / load_salt("msre_fuel").density(mean)  # m^3/s
    core = salt_fraction * area * 2 * radius
    return core / flow, (SALT_OUTSIDE + PLENUMS * area) / flow


def withdrawal(t: float) -> float:
    return TRAVEL * min(t / DURATION, 1.0)


def follow(table, radius):
    """A function tip -> grid: graded as in rods.py, but at the tip instead of the middle plane."""
    def at(tip):
        return smr_rz.graded_grid(table, *BASE, radial_surfaces=[ROD_RADIUS / 100],
                                  axial_surfaces=[-radius, radius, tip], finest=FINEST)

    return at


def halved(mesh):
    def at(tip):
        grid = mesh(tip)
        return GradedGrid(halve(grid.x_edges), halve(grid.y_edges), radial=True)

    return at


def main():
    core = design()
    radius = core["diameter"] / 200
    out, full = (smr_rz.load_table(f"minor_smr_rod_{n}_xs") for n in ("out", "full"))
    half = smr_rz.load_table("minor_smr_rod_half_xs")
    mesh = follow(out, radius)
    grid = mesh(0.0)
    in_core, outside = times(radius, core["salt_fraction"])
    lines = [
        "# Written by motion.py. Diffusion in R-Z, one assumed rod, no temperature feedback.",
        "# The mesh follows the tip. A first version with a fixed mesh gave worths 30 to 70 % too",
        "# large away from the middle plane; the checks of [space_mesh] were added after that.",
        f"grid = [{grid.nx}, {grid.ny}]",
        f"time_in_core_s = {in_core:.2f}",
        f"time_outside_s = {outside:.2f}",
    ]

    def static(table_or_constants, chi):
        c = table_or_constants
        return solve_eigen(grid, c["diffusion"], c["removal"], c["scatter"], c["production"], chi,
                           tolerance=1e-9).k

    k_out = static(transient.blend(grid, out, full, radius, radius), out["chi"])

    def worth_from_the_middle(of, tip):
        states = []
        for position in (0.0, tip):
            states.append(transient.steady(of(position), out, full, position, radius, tolerance=1e-9).k)
        return (1 / states[0] - 1 / states[1]) * 1e5

    lines.append("\n[space_mesh]  # worth from the middle plane, pcm; halved: every cell cut in two")
    for tip in (STEP, TRAVEL):
        used, finer = (worth_from_the_middle(m, tip) for m in (mesh, halved(mesh)))
        fixed = worth_from_the_middle(lambda _: grid, tip)
        lines += [
            f"tip_{tip * 100:g}cm = {used:.1f}",
            f"tip_{tip * 100:g}cm_halved = {finer:.1f}",
            f"tip_{tip * 100:g}cm_change_percent = {(finer / used - 1) * 100:.2f}",
            f"tip_{tip * 100:g}cm_fixed_mesh = {fixed:.1f}",
        ]
        print("\n".join(lines[-4:]), flush=True)
    k_blend = static(transient.blend(grid, out, full, 0.0, radius), out["chi"])
    k_half = smr_rz.solve(half, grid=grid).k
    worth_blend, worth_half = ((1 / k_out - 1 / k) * 1e5 for k in (k_blend, k_half))
    lines += [
        "\n[half_inserted]  # worth, pcm",
        f"from_out_and_full_tables = {worth_blend:.0f}",
        f"from_half_table = {worth_half:.0f}",
        f"difference_percent = {(worth_blend / worth_half - 1) * 100:.2f}",
    ]
    print("\n".join(lines[-4:]), flush=True)

    rest = transient.steady(mesh, out, full, 0.0, radius)
    held = transient.march(rest, lambda t: 0.0, 0.1, 100, floor=0.0)  # every step solved
    after = transient.steady(mesh, out, full, STEP, radius)
    worth = 1 / rest.k - 1 / after.k
    beta, generation = transient.parameters(rest)
    found = transient.march(rest, lambda t: STEP, 0.01, 100)[-1]
    expected = transient.point_kinetics(rest, worth, 1.0)
    lines += [
        "\n[at_rest]",
        f"largest_change_with_rod_held = {np.abs(held - 1).max():.2e}",
        f"delayed_fraction_pcm = {beta.sum() * 1e5:.0f}",
        f"generation_time_s = {generation:.3e}",
        f"step_m = {STEP}",
        f"step_worth_pcm = {worth * 1e5:.1f}",
        f"power_after_1s = {found:.4f}",
        f"point_kinetics_after_1s = {expected:.4f}",
        f"difference_percent = {(found / expected - 1) * 100:.2f}",
    ]
    print("\n".join(lines[-9:]), flush=True)

    flowing = transient.steady(mesh, out, full, 0.0, radius, (in_core, outside))
    held = transient.march(flowing, lambda t: 0.0, 0.1, 100, floor=0.0)  # every step solved
    lines += [
        "\n[flowing]",
        f"delayed_neutrons_lost_pcm = {(1 / flowing.k - 1 / rest.k) * 1e5:.0f}",
        f"largest_change_with_rod_held = {np.abs(held - 1).max():.2e}",
    ]
    print("\n".join(lines[-2:]), flush=True)
    end = DURATION + HOLD
    traces = {}
    for dt in (0.05, 0.025):
        traces[dt] = transient.march(flowing, withdrawal, dt, round(end / dt))
        print(f"movement, dt = {dt}: {traces[dt][round(DURATION / dt) - 1]:.5f} at the end of it",
              flush=True)
    coarse, fine = (traces[dt][round(DURATION / dt) - 1] for dt in (0.05, 0.025))
    finer_start = transient.steady(halved(mesh), out, full, 0.0, radius, (in_core, outside))
    finer = transient.march(finer_start, withdrawal, 0.05, round(DURATION / 0.05))[-1]
    print(f"movement on the halved mesh: {finer:.5f}", flush=True)
    seconds = range(1, int(end) + 1)
    lines += [
        f"\n[movement]  # tip from the middle up by {TRAVEL} m in {DURATION} s, then held",
        f"power_at_end_of_movement = {fine:.4f}",
        f"time_step_halving_percent = {(fine / coarse - 1) * 100:.3f}",
        f"space_mesh_halving_percent = {(finer / coarse - 1) * 100:.3f}",
        f"time_s = {list(seconds)}",
        f"power = [{', '.join(f'{traces[0.025][round(s / 0.025) - 1]:.4f}' for s in seconds)}]",
    ]
    print("\n".join(lines[-6:]), flush=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
