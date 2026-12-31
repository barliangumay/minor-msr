"""MSRE R-Z diffusion against OpenMC on the same model. Writes results.toml next to this file.

    uv run python validation/msre_diffusion/run.py

The cross sections come from one OpenMC run per temperature (generate_xs.py); the temperature
coefficients are also compared with the five-seed means of ../msre_openmc/results.toml.
"""

import tomllib
from pathlib import Path

import numpy as np

from minor.neutronics.msre_rz import load_msre_xs, msre_grid, solve_msre

HERE = Path(__file__).parent
MESHES = ((39, 59), (78, 118), (156, 236))


def binned_power(grid, xs, power) -> np.ndarray:
    """Power over the graphite in the bins of the OpenMC tally, (axial, radial), mean 1."""
    shape = xs["base_power"].shape
    top, radius = xs["z_edges"][-3], xs["r_edges"][2]
    r = np.arange(grid.nx + 1) * grid.dx
    z = xs["z_edges"][0] + np.arange(grid.ny + 1) * grid.dy

    def overlap(cells, bins, radial):
        low = np.maximum(cells[:-1, None], bins[None, :-1])
        high = np.maximum(np.minimum(cells[1:, None], bins[None, 1:]), low)
        return np.pi * (high**2 - low**2) if radial else high - low

    along_r = overlap(r, np.linspace(0, radius, shape[1] + 1), True)
    along_z = overlap(z, np.linspace(0, top, shape[0] + 1), False)
    total = along_z.T @ power @ along_r
    volume = np.outer(along_z.sum(axis=0), along_r.sum(axis=0))
    density = total / volume
    return density / np.average(density, weights=volume)


def coefficients(grid, xs, base):
    hot = float(xs["temperature"] + xs["step"])
    fuel = solve_msre(grid, xs, fuel_temperature=hot).k
    graphite = solve_msre(grid, xs, graphite_temperature=hot).k
    return [(1 / base.k - 1 / k) / float(xs["step"]) for k in (fuel, graphite)]


def main():
    xs = load_msre_xs()
    openmc_k = float(xs["base_keff"])
    reference = [
        (1 / openmc_k - 1 / float(xs[f"{case}_keff"])) / float(xs["step"])
        for case in ("fuel", "graphite")
    ]
    seeds = tomllib.loads((HERE.parent / "msre_openmc" / "results_coefficients_detailed.toml").read_text("utf-8"))
    ks = []
    for mesh in MESHES:
        grid = msre_grid(xs, *mesh)
        ks.append(solve_msre(grid, xs).k)
    grid = msre_grid(xs, *MESHES[1])
    base = solve_msre(grid, xs)
    fuel, graphite = coefficients(grid, xs, base)
    ours = binned_power(grid, xs, base.power)
    ring = 2 * np.arange(xs["base_power"].shape[1]) + 1  # relative volume of the radial bins
    theirs = xs["base_power"] / ring  # the tally holds the power of each bin, not its density
    theirs = theirs / np.average(theirs, weights=np.broadcast_to(ring, theirs.shape))
    difference = ours - theirs
    # radial and axial shapes: average over the other direction, ring volumes as weights
    radial = [p.mean(axis=0) for p in (ours, theirs)]
    axial = [p @ ring / ring.sum() for p in (ours, theirs)]

    def numbers(values, digits=4):
        return "[" + ", ".join(f"{v:.{digits}g}" for v in values) + "]"

    lines = [
        "# Written by run.py.",
        f"cells = {[list(mesh) for mesh in MESHES]}",
        f"keff_by_mesh = {numbers(ks, 6)}",
        f"keff_diffusion = {base.k:.5f}",
        f"keff_openmc = {openmc_k:.5f}",
        f"fuel_coefficient_per_K = [{fuel:.4g}, {reference[0]:.4g}]  # diffusion, OpenMC one seed",
        f"graphite_coefficient_per_K = [{graphite:.4g}, {reference[1]:.4g}]",
        f"fuel_coefficient_five_seeds_per_K = {seeds['fuel_temperature_coefficient_per_K']}",
        "graphite_coefficient_five_seeds_per_K = "
        f"{seeds['graphite_temperature_coefficient_per_K']}",
        f"power_rms_difference = {np.sqrt(np.mean(difference**2)):.4g}",
        f"power_max_difference = {np.abs(difference).max():.4g}",
        f"peak_power = {numbers((ours.max(), theirs.max()))}  # diffusion, OpenMC",
        f"radial_diffusion = {numbers(radial[0])}",
        f"radial_openmc = {numbers(radial[1])}",
        f"axial_diffusion = {numbers(axial[0])}",
        f"axial_openmc = {numbers(axial[1])}",
    ]
    (HERE / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
