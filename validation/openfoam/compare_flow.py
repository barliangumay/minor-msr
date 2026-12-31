"""The OpenFOAM adapter against the internal flow solver. Writes results.toml.

Needs Docker and the image named in minor/adapters/openfoam_flow.py:

    PYTHONPATH=. uv run python validation/openfoam/compare_flow.py
"""

import sys
from pathlib import Path

import numpy as np

from minor.adapters.openfoam_flow import openfoam
from minor.core.grid import Grid
from minor.coupling.cavity import solve_coupled
from minor.data.cnrs import load_cnrs
from minor.thermal.cavity_flow import solve_flow

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "cnrs"))

from compare import distance, read_profile  # noqa: E402
from run import _with_walls  # noqa: E402

LID = 0.5  # m/s


def inner_difference(a, b) -> float:
    """Largest velocity difference away from the walls, m/s: the lid corners are singular."""
    d = np.hypot((a.u - b.u)[:, 1:], (a.v - b.v)[1:])
    n = len(d) // 8
    return float(d[n:-n, n:-n].max())


def main():
    data = load_cnrs()
    lines = ["# Written by compare_flow.py. Velocities in m/s, reactivity in pcm, temperature in K."]
    with openfoam() as foam:
        differences = []
        for n in (32, 64, 128):
            grid = Grid(n, n, data.length, data.length)
            a = foam(grid, data.viscosity, LID)
            b = solve_flow(grid, data.viscosity, LID)
            differences.append(inner_difference(a, b))
            if n == 64:  # step 0.1, the gates of the benchmark, with OpenFOAM's velocities
                # the two gates of ../cnrs/run.py for step 0.1
                for name, profile in (
                    ("ux_BB", _with_walls(grid.y, a.u[:, n // 2], data.length, 0.0, LID)),
                    ("uy_AA", _with_walls(grid.x, a.v[n // 2], data.length, 0.0, 0.0)),
                ):
                    x, reference = read_profile(HERE.parent / "cnrs" / "reference" / "Step01" / name)
                    d, farthest = distance(x, *profile, reference, tuple(reference))
                    lines.append(f"step_0_1_{name} = [{d:.3e}, {farthest:.3e}]  # OpenFOAM, codes")
        lines.append(f"corner_difference_128 = {np.hypot((a.u - b.u)[:, 1:], (a.v - b.v)[1:]).max():.3g}")
        lines.append(f"inner_difference_32_64_128 = [{', '.join(f'{v:.3e}' for v in differences)}]")

        grid = Grid(32, 32, data.length, data.length)
        ours = solve_coupled(grid, data, 1e9, 0.0)
        theirs = solve_coupled(grid, data, 1e9, 0.0, flow_solver=foam, tolerance=1e-6)
        lines += [
            f"step_1_3_k = [{ours.k:.6f}, {theirs.k:.6f}]  # internal, OpenFOAM",
            f"step_1_3_reactivity_difference = {(1 / ours.k - 1 / theirs.k) * 1e5:.2f}",
            f"step_1_3_max_temperature = [{ours.temperature.max():.2f}, "
            f"{theirs.temperature.max():.2f}]",
            "step_1_3_max_velocity = "
            f"[{np.abs(ours.flow.v).max():.5f}, {np.abs(theirs.flow.v).max():.5f}]",
        ]
    (HERE / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
