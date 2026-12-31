"""Salt that turns round the vessel, from the slanted pipes down to the channels. Writes swirl.toml.

Needs Docker and the OpenCFD image (validation/openfoam/README.md), and plenum.toml:

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/swirl.py          about half an hour on WORKERS processes, two if not set

Speed round the vessel w in the gap, from the friction on both walls: dw/dz = -f sqrt(v^2 + w^2) w / (4 b v). Finished
runs of OpenFOAM are kept. Targets W1 to W4: docs/design/design-review.md, thirtieth round.
"""

import math
import os
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from pipe_mouths import CASES as MOUTHS  # noqa: E402
from plenum_use import RADIAL  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import j0, j1  # noqa: E402

from minor.adapters import openfoam_mouth, openfoam_plenum  # noqa: E402
from minor.data.salt import load_salt  # noqa: E402
from minor.design.gap_flow import down_the_gap  # noqa: E402
from minor.design.integral import build, load_choices, load_operation  # noqa: E402
from minor.design.rings import spread  # noqa: E402

OUT = HERE / "swirl.toml"
RINGS, DOWN, ABOVE = 400, 1.2, 0.3  # m of the gap in the model of the mouths; m of it over the face of the core in the wedge
# share of the speed at the inlet of the wedge that turns, and cells across the gap
WEDGES = {"none": (0.0, 4), "turning": (1.0, 4), "turning_fine": (1.0, 8), "twice": (2.0, 4)}


def main():
    built, limits, salt = build(), load_operation(), load_salt("msre_fuel")
    size, inlet, count = built["size"], limits["inlet_temperature"], int(load_choices()["exchanger"]["modules"])
    gap, density, thick = size["inner"] - size["reflector"], salt.density(inlet), salt.viscosity(inlet)
    whole, drop = built["flow"] / density, built["drops"]["core"]
    down = whole / math.pi / (size["inner"] ** 2 - size["reflector"] ** 2)
    done = tomllib.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}

    def save():
        lines = ["# Written by swirl.py. m, m/s, Pa, K. Flow over the mean."]
        for name, row in done.items():
            lines += [f"\n[{name}]", *(f"{k} = {str(v).lower() if isinstance(v, (bool, np.bool_)) else v if isinstance(v, (list, int)) else f'{v:.5g}'}" for k, v in row.items())]
        OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if "gap" not in done:
        groove, slant, _ = MOUTHS["groove_100_mm_along"]
        shape = openfoam_mouth.Mouth(pitch=math.pi * (size["inner"] + size["reflector"]) / count, depth=DOWN, gap=gap, pipe=size["return_pipe"], groove=groove, slant=slant)
        found = openfoam_mouth.solve(shape, whole / count, density, thick, 0.02)
        start = abs(found["round_the_vessel"])
        done["gap"] = {"down": down, "round_1_2_m_down": start, "round_at_the_wedge": down_the_gap(start, down, gap, size["end"] - DOWN + size["core"] - ABOVE, density, thick),
                       "residual": found["largest_residual"]}
        save()
        print(done["gap"], flush=True)
    turning = done["gap"]["round_at_the_wedge"]

    def wedge(name):
        share, cells = WEDGES[name]
        shape = openfoam_plenum.Plenum(core_radius=size["core"], height=0.2, barrel=size["reflector"] - size["core"], gap=gap, downcomer=ABOVE, channels=0.02)
        found = openfoam_plenum.solve(shape, whole, density, thick, drop, gap / cells, iterations=6000 if cells == 4 else 12000, swirl=share * turning)
        rings, radius = found.pop("relative_inflow"), found.pop("radius")
        pick = range(0, len(rings), max(1, len(rings) // 40))
        return {"round_the_vessel": share * turning, "cells_in_gap": cells, "least": float(rings.min()), "most": float(rings.max()), **found,
                "profile_radius": [round(float(radius[i]), 4) for i in pick], "profile": [round(float(rings[i]), 4) for i in pick]}

    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "2"))) as pool:
        jobs = {pool.submit(wedge, n): n for n in WEDGES if n not in done}
        for job in as_completed(jobs):
            done[jobs[job]] = job.result()
            save()
            print(jobs[job], {k: v for k, v in done[jobs[job]].items() if not isinstance(v, list)}, flush=True)

    edges = np.linspace(0, size["core"], RINGS + 1)
    radius, area = (edges[1:] + edges[:-1]) / 2, np.pi * np.diff(edges**2)
    x = brentq(lambda a: a / 2 / j1(a) - RADIAL, 0.1, 2.404)
    power = j0(x * radius / size["core"])
    power /= np.average(power, weights=area)
    rise, middle = limits["outlet_temperature"] - inlet, (inlet + limits["outlet_temperature"]) / 2
    for name in WEDGES:
        below = drop * np.interp(radius, done[name]["profile_radius"], done[name]["profile"])
        found = spread(edges, power, built["flow"] / salt.density(middle), drop, below, salt, inlet, rise, 2 * size["core"], 0.2, size["riser"] / 2)
        done[f"core_{name}"] = {"hottest_outlet": float(found["outlet"].max()), "hottest_at": float(radius[found["outlet"].argmax()]), "least": float(found["flow"].min()),
                                "least_at": float(radius[found["flow"].argmin()]), "most": float(found["flow"].max()), "on_the_axis": float(found["flow"][0]), "at_the_edge": float(found["flow"][-1])}
        print(name, done[f"core_{name}"], flush=True)
    save()


if __name__ == "__main__":
    main()
