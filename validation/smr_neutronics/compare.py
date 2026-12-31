"""Diffusion, SP3 and multigroup Monte Carlo of MINOR-SMR with the same group constants.

Writes results.toml next to this file. Needs the table of generate_xs.py and OpenMC (no
cross-section library: the multigroup one is made from the table):

    PYTHONPATH=. python validation/smr_neutronics/compare.py
    PYTHONPATH=. python validation/smr_neutronics/compare.py --burnt  # writes results_burnt.toml
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import openmc
from common import LAYERS, RINGS, design, mesh_power, power_tally

from minor.adapters import openmc_xs
from minor.neutronics import smr_rz

OUTPUT = Path(__file__).parent / "results.toml"
MESHES = ((70, 140), (140, 280))  # radial, axial cells: the second halves the width of the first
PARTICLES, BATCHES, INACTIVE = 40000, 500, 100
SEEDS = range(1, 9)  # independent runs: the core is large and one run understates its uncertainty


def multigroup(table, radius):
    """Mean of independent runs, with the standard error from their spread."""
    found = []
    for seed in SEEDS:
        with tempfile.TemporaryDirectory() as folder:
            model = openmc_xs.multigroup_model(table, folder, PARTICLES, BATCHES, INACTIVE, seed)
            model.tallies = openmc.Tallies([power_tally(radius * 100)])
            with openmc.StatePoint(model.run(cwd=folder, output=False)) as result:
                found.append((result.keff.nominal_value, mesh_power(result, radius * 100)[0]))
        print(f"seed {seed}: keff {found[-1][0]:.5f}", flush=True)
    k, power = (np.array([run[i] for run in found]) for i in (0, 1))
    mean, error = (
        [f(a) for a in (k, power)]
        for f in (lambda a: a.mean(axis=0), lambda a: a.std(axis=0, ddof=1) / np.sqrt(len(a)))
    )
    return mean[0], error[0], mean[1], error[1]


def rows(values):
    return "[\n" + "".join(f"  [{', '.join(f'{v:.4f}' for v in row)}],\n" for row in values) + "]"


def main(name="minor_smr_xs", output=OUTPUT):
    table = smr_rz.load_table(name)
    radius = design()["diameter"] / 200  # m
    reference, error, power, power_error = multigroup(table, radius)
    lines = [
        "# Written by compare.py. k and power of MINOR-SMR, all with the same 8-group constants.",
        f'openmc_version = "{openmc.__version__}"',
        "\n[continuous_energy]  # the run that gave the constants",
        f"keff = {float(table['keff']):.5f}\nstandard_error = {float(table['keff_error']):.5f}",
        "\n[multigroup_monte_carlo]",
        f"seeds = {list(SEEDS)}",
        f"keff = {reference:.5f}\nstandard_error = {error:.5f}",
        f"largest_power_standard_error = {power_error.max():.4f}",
        f"difference_from_continuous_energy_pcm = {(reference - table['keff']) * 1e5:.0f}",
        "largest_power_difference_from_continuous_energy = "
        f"{np.abs(power - table['power']).max():.4f}",
        f"power = {rows(power)}  # {LAYERS} layers from the bottom, {RINGS} rings from the axis",
    ]
    for name, sp3 in (("diffusion", False), ("sp3", True)):
        coarse, fine = (smr_rz.solve(table, nr, nz, sp3=sp3) for nr, nz in MESHES)
        found = smr_rz.power_on_mesh(table, fine.power, radius, radius, RINGS, LAYERS)
        lines += [
            f"\n[{name}]",
            f"keff = {fine.k:.5f}",
            f"mesh_halving_pcm = {(fine.k - coarse.k) * 1e5:.1f}",
            f"difference_pcm = {(fine.k - reference) * 1e5:.0f}",
            f"largest_power_difference = {np.abs(found - power).max():.4f}",
            f"power = {rows(found)}",
        ]
        print("\n".join(lines[-6:-1]), flush=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["--burnt"]:
        main("minor_smr_burnt_xs", OUTPUT.with_name("results_burnt.toml"))
    else:
        main()
