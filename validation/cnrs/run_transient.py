"""Run CNRS benchmark step 2.1 and write results_transient.toml next to this file.

100 x 100 cells, 200 time steps per period (as TUD Delft). About an hour and a half.
"""

from pathlib import Path

import numpy as np
from compare import distance
from run import LID_VELOCITY, POWER

from minor.core.grid import Grid
from minor.coupling.cavity import solve_coupled
from minor.coupling.cavity_transient import frequency_response
from minor.data.cnrs import load_cnrs

HERE = Path(__file__).parent
FREQUENCIES = (0.0125, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8)  # Hz


def reference(name):
    """Frequencies (ascending) and {code: values} of `gain` or `phase_shift`.

    The header of these two files has no units after the code names, unlike the profiles.
    """
    lines = (HERE / "reference" / "Step21" / name).read_text(encoding="utf-8").splitlines()
    codes = lines[0].split()[2:]  # after "f (Hz)"
    values = np.array([line.split() for line in lines[1:] if line.strip()], dtype=float)[::-1]
    return values[:, 0], {code: values[:, i + 1] for i, code in enumerate(codes)}


def main(cells: int = 100, steps_per_period: int = 200):
    data = load_cnrs()
    grid = Grid(cells, cells, data.length, data.length)
    start = solve_coupled(grid, data, POWER, LID_VELOCITY, tolerance=1e-9)
    response = []
    for frequency in FREQUENCIES:
        gain, phase = frequency_response(grid, data, start, frequency, steps_per_period)
        print(f"{frequency} Hz: gain {gain:.4f}, phase {phase:.2f}", flush=True)
        response.append((gain, phase))
    lines = [
        f"# Written by run_transient.py: {cells} x {cells} cells, {steps_per_period} steps per period.",
        "# distance: at each frequency, [MINOR to the mean of the codes, farthest code],",
        "# relative to the mean. phase in degrees.",
        f"frequency_Hz = {list(FREQUENCIES)}",
    ]
    for index, name in enumerate(("gain", "phase_shift")):
        ours = np.array([row[index] for row in response])
        f, codes = reference(name)
        distances = []
        for i, frequency in enumerate(FREQUENCIES):
            point = {code: values[i : i + 1] for code, values in codes.items()}
            d, farthest = distance(
                np.array([frequency]), np.array([frequency]), ours[i : i + 1], point, tuple(point)
            )
            distances.append(f"[{d:.3e}, {farthest:.3e}]")
        assert np.allclose(f, FREQUENCIES)
        lines.append(f"{name} = [{', '.join(f'{v:.4f}' for v in ours)}]")
        lines.append(f"{name}_distance = [{', '.join(distances)}]")
    (HERE / "results_transient.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
