"""CNRS benchmark step 2.1 in X-Y-Z, beside the 2D march on the same x-y cells.

Writes results_transient_3d.toml next to this file.
"""

from functools import partial
from pathlib import Path

import numpy as np
from compare import distance
from run import LID_VELOCITY, POWER
from run_transient import FREQUENCIES, reference

from minor.core.grid import Grid
from minor.coupling.cavity import solve_coupled
from minor.coupling.cavity_transient import frequency_response
from minor.coupling.cavity_transient_3d import march_3d
from minor.data.cnrs import load_cnrs

HERE = Path(__file__).parent
CELLS, LAYERS, STEPS = 50, 4, 100


def main():
    data = load_cnrs()
    grid = Grid(CELLS, CELLS, data.length, data.length)
    start = solve_coupled(grid, data, POWER, LID_VELOCITY, tolerance=1e-9)
    found = {"l2": [], "l3": []}
    for frequency in FREQUENCIES:
        for name, marcher in (("l2", None), ("l3", partial(march_3d, layers=LAYERS))):
            gain, phase = frequency_response(grid, data, start, frequency, STEPS, marcher=marcher)
            print(f"{frequency} Hz {name}: gain {gain:.5f}, phase {phase:.3f}", flush=True)
            found[name].append((gain, phase))
    l2, l3 = np.array(found["l2"]), np.array(found["l3"])
    lines = [
        f"# Written by run_transient_3d.py: {CELLS} x {CELLS} x {LAYERS} cells, {STEPS} steps per period.",
        "# distance: at each frequency, [3D to the mean of the codes, farthest code], relative to the",
        "# mean. phase in degrees. difference: 3D minus the 2D march on the same x-y cells.",
        f"frequency_Hz = {list(FREQUENCIES)}",
    ]
    for index, name in enumerate(("gain", "phase_shift")):
        ours = l3[:, index]
        _, codes = reference(name)
        distances = []
        for i, frequency in enumerate(FREQUENCIES):
            point = {code: values[i : i + 1] for code, values in codes.items()}
            d, farthest = distance(
                np.array([frequency]), np.array([frequency]), ours[i : i + 1], point, tuple(point)
            )
            distances.append(f"[{d:.3e}, {farthest:.3e}]")
        lines.append(f"{name} = [{', '.join(f'{v:.4f}' for v in ours)}]")
        lines.append(f"{name}_2d = [{', '.join(f'{v:.4f}' for v in l2[:, index])}]")
        difference = ours / l2[:, index] - 1 if name == "gain" else ours - l2[:, index]
        lines.append(f"{name}_difference = [{', '.join(f'{v:.2e}' for v in difference)}]")
        lines.append(f"{name}_distance = [{', '.join(distances)}]")
    (HERE / "results_transient_3d.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
