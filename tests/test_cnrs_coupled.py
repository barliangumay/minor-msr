"""CNRS benchmark, coupled steady steps 1.1 to 1.4, against all participating codes.

The full run (validation/cnrs/run_coupled.py, 200 x 200 cells) takes too long for the tests.
Here the reactivity changes are computed on 64 x 64 cells, and the profile gates are checked
in the recorded results of the full run.
"""

import sys
import tomllib
from pathlib import Path

from minor.core.grid import Grid
from minor.coupling.cavity import solve_coupled
from minor.data.cnrs import load_cnrs

HERE = Path(__file__).parents[1] / "validation" / "cnrs"
sys.path.insert(0, str(HERE))

from run_coupled import BANDS, band_1_4, rho  # noqa: E402

DATA = load_cnrs()
GRID = Grid(64, 64, DATA.length, DATA.length)


def test_reactivity_changes_on_a_coarse_mesh():
    def solve(power, lid, **kwargs):
        return solve_coupled(GRID, DATA, power, lid, **kwargs)

    static = rho(solve(1e9, 0.0, moving_precursors=False, feedback=False, buoyancy=False).k)
    one = rho(solve(1e9, 0.5, feedback=False, buoyancy=False).k)
    two = rho(solve(1e9, 0.5, buoyancy=False).k)
    three = rho(solve(1e9, 0.0).k)
    for step, value in (("1.1", one - static), ("1.2", two - one), ("1.3", three - static)):
        low, high = BANDS[step]
        assert low <= value <= high, step
    for lid, power in ((0.0, 0.2), (0.5, 0.6)):
        low, high = band_1_4(lid, power)
        assert low <= rho(solve(power * 1e9, lid).k) - static <= high, (lid, power)


def test_recorded_full_run_passes():
    results = tomllib.loads((HERE / "results_coupled.toml").read_text(encoding="utf-8"))
    profiles = {name: v for name, v in results.items() if name.startswith("Step")}
    assert len(profiles) == 13
    for name, (ours, farthest) in profiles.items():
        assert ours <= farthest, name
    for step, (low, high) in BANDS.items():
        assert low <= results[f"rho_{step}"] <= high, step
    for i, lid in enumerate((0.0, 0.1, 0.2, 0.3, 0.4, 0.5)):
        for j, power in enumerate((0.2, 0.4, 0.6, 0.8, 1.0)):
            low, high = band_1_4(lid, power)
            assert low <= results["table_1_4"][i][j] <= high, (lid, power)
