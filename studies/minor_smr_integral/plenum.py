"""CFD of the plenum under the core of the one-vessel layout. Writes plenum.toml.

Needs Docker and the OpenCFD image (validation/openfoam/README.md):

    PYTHONPATH=. python studies/minor_smr_integral/plenum.py [CASE ...]

Salt comes down the gap at the wall, runs inwards under the reflector, which is the "barrel" of the model here, and
rises into the core. Finished cases are kept. Targets X1 to X4: docs/design/design-review.md, fourteenth round.
"""

import os
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from minor.adapters.openfoam_plenum import Plenum, solve
from minor.data.salt import load_salt
from minor.design.integral import build

OUT = Path(__file__).parent / "plenum.toml"
INLET = 838.7  # K
# cells across the gap; drop over the channels with their orifices, Pa (None: channels as designed); height of the plenum, m
CASES = {"base": (4, None, 0.2), "fine": (8, None, 0.2), "orifices_5_kPa": (4, 5e3, 0.2), "orifices_10_kPa": (4, 1e4, 0.2), "orifices_20_kPa": (4, 2e4, 0.2),
         "height_300_mm": (4, None, 0.3)}


def case(name: str) -> dict:
    cells, drop, height = CASES[name]
    built = build()
    size, salt = built["size"], load_salt("msre_fuel")
    gap = size["inner"] - size["reflector"]
    shape = Plenum(core_radius=size["core"], height=height, barrel=size["reflector"] - size["core"], gap=gap, downcomer=0.3, channels=0.02)
    density = salt.density(INLET)
    found = solve(shape, built["flow"] / density, density, salt.viscosity(INLET), drop or built["drops"]["core"], gap / cells, iterations=6000 if cells == 4 else 12000)
    rings = found.pop("relative_inflow")
    radius = found.pop("radius")
    row = {"cells_in_gap": cells, "channel_drop": drop or built["drops"]["core"], "height": height, "gap": gap,
           "lowest": float(rings.min()), "highest": float(rings.max()), "lowest_at": float(radius[rings.argmin()]), "highest_at": float(radius[rings.argmax()])} | found
    pick = range(0, len(rings), max(1, len(rings) // 40))
    return row | {"profile_radius": [round(float(radius[i]), 4) for i in pick], "profile": [round(float(rings[i]), 4) for i in pick]}


def text(value) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value) if isinstance(value, (list, int)) else f"{value:.5g}"


def main():
    done = tomllib.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "3"))) as pool:
        jobs = {pool.submit(case, name): name for name in (sys.argv[1:] or CASES) if name not in done}
        for job in as_completed(jobs):
            done[jobs[job]] = job.result()
            lines = ["# Written by plenum.py. SI units. profile: inflow of a ring over the mean, minus 1."]
            for name in CASES:
                if name in done:
                    lines += [f"\n[{name}]", *(f"{k} = {text(v)}" for k, v in done[name].items())]
            OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
            row = done[jobs[job]]
            print(jobs[job], {k: row[k] for k in ("lowest", "highest", "plenum_pressure_drop", "converged", "largest_residual", "cells")}, flush=True)


if __name__ == "__main__":
    main()
