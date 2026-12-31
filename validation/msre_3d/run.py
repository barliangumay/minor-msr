"""MSRE diffusion in X-Y-Z against R-Z with the same cross sections. Writes results.toml.

    uv run python validation/msre_3d/run.py
"""

from pathlib import Path

import numpy as np

from minor.neutronics.msre_3d import solve_msre_3d
from minor.neutronics.msre_rz import load_msre_xs, msre_grid, solve_msre

HERE = Path(__file__).parent
MESHES = ((32, 40), (48, 60), (64, 80))


def azimuthal_average(core, grid) -> np.ndarray:
    """The 3D power averaged over rings of the R-Z grid, (nz, nr); nan where no cell falls."""
    n = core.power.shape[1]
    x = core.origin[0] + (np.arange(n) + 0.5) * core.widths[0]
    ring = np.minimum((np.hypot(x[None, :], x[:, None]) / grid.dx).astype(int), grid.nx - 1)
    z = (np.arange(core.power.shape[0]) + 0.5) * core.widths[2]
    level = np.minimum((z / grid.dy).astype(int), grid.ny - 1)
    total, count = np.zeros(grid.shape), np.zeros(grid.shape)
    for k, j in enumerate(level):
        np.add.at(total[j], ring[core.fill[k]], core.power[k][core.fill[k]])
        np.add.at(count[j], ring[core.fill[k]], 1)
    with np.errstate(invalid="ignore"):
        return total / count


def main():
    xs = load_msre_xs()
    # the k of R-Z moves by 1 % between coarse meshes (thin walls), so a fine one is the reference
    fine = solve_msre(msre_grid(xs, 156, 236), xs).k
    lines = [
        "# Written by run.py. keff, and the difference of the power from R-Z on rings as wide",
        "# as the 3D cells (mean 1).",
        f"keff_rz_fine = {fine:.5f}",
    ]
    for n, nz in MESHES:
        core = solve_msre_3d(xs, n, nz)
        # R-Z on rings as wide as the 3D cells and the same levels
        grid = msre_grid(xs, n // 2, nz)
        flat = solve_msre(grid, xs)
        three = azimuthal_average(core, grid)
        here = np.isfinite(three)
        # both to the same mean over the compared rings
        weight = grid.volumes[here]
        ours = three[here] / np.average(three[here], weights=weight)
        theirs = flat.power[here] / np.average(flat.power[here], weights=weight)
        rms = np.sqrt(np.average((ours - theirs) ** 2, weights=weight))
        lines += [
            f"\n[mesh_{n}x{nz}]",
            f"keff_3d = {core.k:.5f}",
            f"keff_rz_same_spacing = {flat.k:.5f}",
            f"power_rms_difference = {rms:.4f}",
            f"peak_3d = {core.power.max():.3f}",
        ]
        print("\n".join(lines[-5:]), flush=True)
    (HERE / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
