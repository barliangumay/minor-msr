"""Flow of the channels with the plenum under the core, the space over it and the weight of the salt together. Writes over_the_core.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/over_the_core.py          seconds; needs plenum.toml
    PYTHONPATH=. python -W ignore studies/minor_smr_integral/over_the_core.py --cfd           also OpenFOAM in Docker, some minutes

Pressure under the core: that of the CFD of round 14. Power over the radius as in plenum_use.py. Targets T1 to T4:
docs/design/design-review.md, twenty-sixth round.
"""

import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from plenum_use import RADIAL  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import j0, j1  # noqa: E402

from minor.data.salt import load_salt  # noqa: E402
from minor.design.integral import Natural, build, heights, load_choices, load_operation, size_coil  # noqa: E402
from minor.design.reference import load_design  # noqa: E402
from minor.design.rings import spread  # noqa: E402

RINGS = 400
# free height over the core, m (None: even pressure); channels, Pa; diameter of the riser at its foot, m; weight of the salt counted; plenum under the core
CASES = {"even": (None, None, None, False, None), "weight_alone": (None, None, None, True, None), "under_the_core_alone": (None, None, None, False, "base"),
         "over_the_core_alone": (0.2, None, None, False, None), "as_drawn": (0.2, None, None, True, "base"), "as_drawn_fine": (0.2, None, None, True, "fine"),
         "free_100_mm": (0.1, None, None, True, "base"), "free_150_mm": (0.15, None, None, True, "base"), "free_300_mm": (0.3, None, None, True, "base"),
         "foot_800_mm": (0.2, None, 0.8, True, "base"), "free_100_mm_foot_800_mm": (0.1, None, 0.8, True, "base"),
         "orifices_10_kPa": (0.2, 1e4, None, True, "orifices_10_kPa"), "free_100_mm_orifices_10_kPa": (0.1, 1e4, None, True, "orifices_10_kPa")}
CFD = {"cfd_200_mm": (0.2, 0.01), "cfd_200_mm_fine": (0.2, 0.005), "cfd_100_mm": (0.1, 0.005)}  # free height, size of a cell, m


def text(row: dict) -> list[str]:
    return [f"{k} = {str(v).lower() if isinstance(v, bool) else v if isinstance(v, (list, int)) else f'{v:.5g}'}" for k, v in row.items()]


def main():
    built, limits, salt = build(), load_operation(), load_salt("msre_fuel")
    size, inlet = built["size"], limits["inlet_temperature"]
    rise, middle = limits["outlet_temperature"] - inlet, (inlet + limits["outlet_temperature"]) / 2
    edges = np.linspace(0, size["core"], RINGS + 1)
    radius, area = (edges[1:] + edges[:-1]) / 2, np.pi * np.diff(edges**2)
    x = brentq(lambda a: a / 2 / j1(a) - RADIAL, 0.1, 2.404)
    power = j0(x * radius / size["core"])
    power /= np.average(power, weights=area)
    known = tomllib.loads((HERE / "plenum.toml").read_text(encoding="utf-8"))
    whole, tall, out = built["flow"] / salt.density(middle), 2 * size["core"], {}

    def rings(height, drop, foot, weight, under):
        drop = drop or built["drops"]["core"]
        below = np.zeros(RINGS) if under is None else drop * np.interp(radius, known[under]["profile_radius"], known[under]["profile"])
        return spread(edges, power, whole, drop, below, salt, inlet, rise, tall, height, (foot or size["riser"]) / 2, weight=weight)

    for name, case in CASES.items():
        found = rings(*case)
        hot = int(found["outlet"].argmax())
        out[name] = {"hottest_outlet": found["outlet"].max(), "hottest_at": radius[hot], "axis_outlet": found["outlet"][0], "edge_outlet": found["outlet"][-1],
                     "lowest_flow": found["flow"].min(), "highest_flow": found["flow"].max(), "flow_at_the_edge": found["flow"][-1], "pressure_at_the_riser": found["over"].min(),
                     "profile_radius": [round(float(r), 3) for r in radius[::10]], "profile": [round(float(f), 3) for f in found["flow"][::10]],
                     "outlet_of_ring": [round(float(t), 1) for t in found["outlet"][::10]]}
    # pumps stopped: flow and rise of the salt from what circulates by itself with the coils cooled
    coil = size_coil(load_choices(), limits)[0]
    by_itself = Natural(load_choices(), heights(load_choices(), coil, load_design()["core"], limits), coil, load_design()["core"], limits)
    for share in (0.05, 0.03, 0.01):
        flow, top = by_itself.flow(share * limits["thermal_power"], inlet)
        part = flow / built["flow"]
        found = spread(edges, power, whole * part, built["drops"]["core"] * part, np.zeros(RINGS), salt, inlet, top - inlet, tall, 0.2, size["riser"] / 2)
        out[f"pumps_stopped_{100 * share:g}_percent"] = {"flow_over_full": part, "mean_outlet": top, "hottest_outlet": found["outlet"].max(), "edge_outlet": found["outlet"][-1],
                                                         "lowest_flow": found["flow"].min(), "highest_flow": found["flow"].max(), "hottest_if_even": inlet + (top - inlet) * power.max()}
    if "--cfd" in sys.argv:
        from minor.adapters.openfoam_outlet import OutletPlenum, solve

        density, thick, drop = salt.density(middle), salt.viscosity(middle), built["drops"]["core"]

        def run(name):
            height, cell = CFD[name]
            shape = OutletPlenum(core_radius=size["core"], height=height, riser=size["riser"] / 2, length=1.0, channels=0.02)
            return solve(shape, whole, density, thick, drop, cell)

        with ThreadPoolExecutor(3) as pool:
            for name, row in zip(CFD, pool.map(run, CFD), strict=True):
                height, _ = CFD[name]
                mine = rings(height, None, None, False, None)["flow"]
                r, flow = row.pop("radius"), 1 + row.pop("relative_flow")
                apart = np.interp(r, radius, mine) - flow
                free = r > size["riser"]  # outside twice the radius of the riser
                pick = range(0, len(r), max(1, len(r) // 40))
                out[name] = {"height": height, **row, "largest_difference_from_rings": float(np.abs(apart[free]).max()), "difference_at": float(r[free][np.abs(apart[free]).argmax()]),
                             "highest_flow": float(flow.max()), "lowest_flow": float(flow.min()), "profile_radius": [round(float(r[i]), 4) for i in pick], "profile": [round(float(flow[i]), 4) for i in pick]}
    elif (HERE / "over_the_core.toml").exists():
        out |= {k: v for k, v in tomllib.loads((HERE / "over_the_core.toml").read_text(encoding="utf-8")).items() if k in CFD}
    lines = ["# Written by over_the_core.py. K, m, Pa. Flow over the mean."]
    for name, row in out.items():
        lines += [f"\n[{name}]", *text({k: float(v) if isinstance(v, np.floating) else v for k, v in row.items()})]
    (HERE / "over_the_core.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name, row in out.items():
        print(name, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
