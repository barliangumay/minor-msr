"""OpenMC random ray on the multigroup model of MINOR-SMR, fresh and burnt salt (step 10f).

Writes random_ray.toml next to this file. Needs the two tables and results.toml and
results_burnt.toml of compare.py:

    PYTHONPATH=. python validation/smr_neutronics/random_ray.py
"""

import math
import tempfile
import tomllib
from itertools import pairwise
from pathlib import Path

import numpy as np
import openmc
from common import LAYERS, RINGS, design, mesh_power, power_tally
from compare import rows

from minor.adapters import openmc_xs
from minor.neutronics import smr_rz

HERE = Path(__file__).parent
CASES = {"fresh": ("minor_smr_xs", "results.toml"), "burnt": ("minor_smr_burnt_xs", "results_burnt.toml")}
WIDTHS = (5.0, 2.5)  # cm, largest width of a flat source region
FINEST = 1.25  # cm, fresh salt only, added after the coarser ones missed: where k goes
# The source iteration is not accelerated. With 4000 inactive batches the fine regions had not
# settled: at 2.5 cm the power moved from 0.088 to 0.020 off the reference between 4000 and 9000.
RAYS, BATCHES, INACTIVE = 8000, 15000, 14000
DEAD, ACTIVE = 300.0, 1500.0  # cm of each ray
SEED = 1


def divided(edges, width):
    """`edges` with every interval cut into equal parts no wider than `width`."""
    out = [edges[0]]
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        out += list(np.linspace(low, high, math.ceil((high - low) / width) + 1)[1:])
    return np.array(out)


BLACK = 10.0  # 1/cm, of the corners that stand in for the vacuum outside the cylinder


def in_a_box(model, folder, outer_radius, z):
    """Random ray takes its starting points from a box only: fill the corners of one around the
    cylinder with a material that takes every neutron and gives none back."""
    groups = openmc.mgxs.EnergyGroups(openmc_xs.EDGES)
    library = openmc.MGXSLibrary.from_hdf5(f"{folder}/mgxs.h5")
    data = openmc.XSdata("black", groups)
    data.order = 0
    data.set_total(np.full(openmc_xs.GROUPS, BLACK))
    data.set_absorption(np.full(openmc_xs.GROUPS, BLACK))
    data.set_scatter_matrix(np.zeros((openmc_xs.GROUPS, openmc_xs.GROUPS, 1)))
    library.add_xsdata(data)
    library.export_to_hdf5(f"{folder}/mgxs.h5")
    black = openmc.Material(name="black")
    black.set_density("macro", 1.0)
    black.add_macroscopic("black")
    model.materials.append(black)
    surfaces = model.geometry.get_all_surfaces().values()
    cylinder = next(s for s in surfaces
                    if isinstance(s, openmc.ZCylinder) and s.boundary_type == "vacuum")
    cylinder.boundary_type = "transmission"
    planes = sorted((s for s in surfaces if isinstance(s, openmc.ZPlane)
                     and s.boundary_type == "vacuum"), key=lambda s: s.z0)
    box = openmc.model.RectangularPrism(2 * outer_radius + 2, 2 * outer_radius + 2,
                                        boundary_type="vacuum")
    model.geometry.root_universe.add_cell(
        openmc.Cell(fill=black, region=+cylinder & -box & +planes[0] & -planes[-1]))


def run(table, radius, width, rays=RAYS):
    """(k, its deviation, power on the mesh) with flat source regions of `width` cm."""
    r, z = table["r_edges"] * 100, table["z_edges"] * 100
    # the source regions follow the regions of the table and the mesh of the power
    r_grid = divided(np.unique(np.round([*r, *np.linspace(0, radius, RINGS + 1)], 6)), width)
    z_grid = divided(np.unique(np.round([*z, *np.linspace(-radius, radius, LAYERS + 1)], 6)), width)
    with tempfile.TemporaryDirectory() as folder:
        model = openmc_xs.multigroup_model(table, folder, rays, BATCHES, INACTIVE, SEED)
        model.tallies = openmc.Tallies([power_tally(radius)])
        in_a_box(model, folder, r[-1], z)
        space = openmc.stats.Box((-r[-1] - 1, -r[-1] - 1, z[0]), (r[-1] + 1, r[-1] + 1, z[-1]))
        model.settings.random_ray = {
            "distance_inactive": DEAD, "distance_active": ACTIVE,
            "ray_source": openmc.IndependentSource(space=space),
            "source_region_meshes": [(openmc.CylindricalMesh(r_grid=r_grid, z_grid=z_grid),
                                      [model.geometry.root_universe])],
        }
        model.settings.source = []
        with openmc.StatePoint(model.run(cwd=folder, output=False)) as result:
            k = result.keff
            power = mesh_power(result, radius)[0]
    return k.nominal_value, k.std_dev, power, (len(r_grid) - 1) * (len(z_grid) - 1)


def main():
    radius = design()["diameter"] / 2  # cm
    lines = [
        "# Written by random_ray.py. Against the multigroup Monte Carlo of compare.py on the same",
        "# constants. One seed; standard_error is from correlated batches and so too small. The",
        "# finest regions were added after the coarser ones had missed the target. A first",
        "# run with 4000 inactive batches had not converged and is replaced by this one.",
        f'openmc_version = "{openmc.__version__}"',
        f"batches = {BATCHES}\ninactive = {INACTIVE}",
        f"ray_length_cm = [{DEAD}, {ACTIVE}]",
    ]
    for case, (name, results) in CASES.items():
        table = smr_rz.load_table(name)
        reference = tomllib.loads((HERE / results).read_text(encoding="utf-8"))["multigroup_monte_carlo"]
        found = []
        widths = (*WIDTHS, FINEST) if case == "fresh" else WIDTHS
        for width in widths:
            rays = 2 * RAYS if width == FINEST else RAYS
            k, sigma, power, regions = run(table, radius, width, rays)
            found.append(k)
            print(f"{case} {width} cm, {regions} regions: keff {k:.5f} +/- {sigma:.5f}", flush=True)
            lines += [
                f"\n[{case}.width_{str(width).replace('.', 'p')}cm]",
                f"source_regions = {regions}\nrays = {rays}",
                f"keff = {k:.5f}\nstandard_error = {sigma:.5f}",
                f"difference_pcm = {(k - reference['keff']) * 1e5:.0f}",
                f"largest_power_difference = {np.abs(power - np.array(reference['power'])).max():.4f}",
                f"power = {rows(power)}",
            ]
        lines += [f"\n[{case}]", "halving_the_regions_pcm = ["
                  + ", ".join(f"{(b - a) * 1e5:.0f}" for a, b in pairwise(found)) + "]"]
        (HERE / "random_ray.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
