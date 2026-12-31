"""Mouths of the six pipes in the gap at the vessel wall, in three dimensions. Writes pipe_mouths.toml.

Needs Docker and the OpenCFD image (validation/openfoam/README.md):

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/pipe_mouths.py [CASE ...]        half an hour on WORKERS processes, three if not set

Finished cases are kept. Targets J1 to J3: docs/design/design-review.md, twenty-eighth round.
"""

import math
import os
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from minor.adapters.openfoam_mouth import Mouth, solve
from minor.data.salt import load_salt
from minor.design.integral import build, load_choices, load_operation
from minor.thermal.heat_transfer import tube_nusselt

HERE = Path(__file__).parent
OUT = HERE / "pipe_mouths.toml"
# groove, m deeper than the gap; slant of the pipe, degrees; size of a cell, m
CASES = {"as_drawn": (0.0, 0.0, 0.012), "groove_60_mm": (0.06, 0.0, 0.012), "groove_60_mm_along": (0.06, 60.0, 0.012), "groove_100_mm_along": (0.10, 60.0, 0.012),
         "as_drawn_coarse": (0.0, 0.0, 0.02), "groove_60_mm_along_coarse": (0.06, 60.0, 0.02), "groove_100_mm_along_coarse": (0.10, 60.0, 0.02)}


def case(name: str) -> dict:
    groove, slant, cell = CASES[name]
    built, choices, salt, cold = build(), load_choices(), load_salt("msre_fuel"), load_operation()["inlet_temperature"]
    size, count = built["size"], int(choices["exchanger"]["modules"])
    gap = size["inner"] - size["reflector"]
    density, thick, conducts = salt.density(cold), salt.viscosity(cold), salt.conductivity(cold)
    shape = Mouth(pitch=math.pi * (size["inner"] + size["reflector"]) / count, depth=1.2, gap=gap, pipe=choices["ducts"]["return_pipe"], groove=groove, slant=slant)
    found = solve(shape, built["flow"] / density / count, density, thick, cell)
    speed, wide = found.pop("speed"), np.where(found.pop("in_groove"), gap + groove, gap)
    leaving = tomllib.loads((HERE / "vessel_wall.toml").read_text(encoding="utf-8"))["metal"]["heat_flux_out"]
    prandtl = thick * salt.heat_capacity(cold) / conducts
    film = np.array([[tube_nusselt(density * max(u, 1e-3) * 2 * b / thick, prandtl) * conducts / 2 / b if u == u else np.nan for u, b in zip(row, wide, strict=True)] for row in speed])
    foot = speed[:, -3]
    return {"groove": groove, "slant": slant, "cell": cell, **found, "slowest": float(np.nanmin(speed)), "coldest_wall": cold - leaving / float(np.nanmin(film)),
            "share_of_the_wall_under_800_K": float(np.nanmean(cold - leaving / film < 800.0)), "foot_least_over_mean": float(np.nanmin(foot) / np.nanmean(foot)), "foot_most_over_mean": float(np.nanmax(foot) / np.nanmean(foot))}


def main():
    done = tomllib.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "3"))) as pool:
        jobs = {pool.submit(case, name): name for name in (sys.argv[1:] or CASES) if name not in done}
        for job in as_completed(jobs):
            done[jobs[job]] = job.result()
            lines = ["# Written by pipe_mouths.py. m, degrees, Pa, m/s, K. loss: from the pipe to 1.2 m under the top, velocity heads counted."]
            for name in CASES:
                if name in done:
                    lines += [f"\n[{name}]", *(f"{k} = {v if isinstance(v, int) else f'{v:.5g}'}" for k, v in done[name].items())]
            OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(jobs[job], done[jobs[job]], flush=True)


if __name__ == "__main__":
    main()
