"""Heat from the hot coolant pipes into the concrete of the silo wall, with water tubes round them. Writes pipe_heat.toml.

    PYTHONPATH=. python studies/minor_smr_integral/pipe_heat.py       some seconds

Targets P1 to P7: docs/design/design-review.md, forty-first round.
"""

import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np

from minor.design.integral import load_choices
from minor.design.pipe_hole import Concrete, Hole
from minor.design.reference import load_design

HERE = Path(__file__).parent
NEAR, SHORT = 366.5, 450.0  # K, ACI 349 beside hot pipes, and for a short time, as reports quote it
INSULATION = {"fibre": 0.10, "microporous": 0.03}  # W/(m K) near 600 to 670 K, from data sheets
TUBES = (0, 4, 8, 12, 16)
POOR = 2.0  # W/(m K), concrete that conducts 20 % worse
WATER, HALL, FILM = 308.0, 313.0, 5.0  # K, K, W/(m^2 K) at the ends of the hole
FAR = 0.3  # m from the hole, where the limit for concrete in general holds
PIPE, ROUND = 0.15, 2.0  # m
DAY = 86400.0


def main():
    choices, hot = load_choices(), load_design()["coolant"]["hot_temperature"]
    gas = tomllib.loads((HERE / "decided.toml").read_text(encoding="utf-8"))["concrete_warm_one_cooler_lost"]["value"]
    general = choices["concrete"]["temperature_limit"]
    bare = Hole(PIPE, choices["openings"]["pipe_insulation"], 0.1, choices["concrete"]["wall"], ROUND, conducts=2.5, holds=3500.0 * 900.0)

    def found(hole: Hole, cells=(60, 60)) -> dict:
        model = Concrete(hole, hot, (gas, HALL), WATER, FILM, cells)
        field = model.steady()
        given, taken = model.heat(field)
        return {"hole": float(model.edge(field).max()), "far": model.outside(field, FAR), "heat": given, "to_water": taken}

    out = {"limits": {"hole": NEAR, "far": general, "short": SHORT, "pipe": hot, "gas": gas}}
    chosen = None
    for name, conducts in INSULATION.items():
        for tubes in TUBES:
            hole = replace(bare, insulates=conducts, tubes=tubes)
            cases = {"all": hole, "insulation_30_percent_worse": replace(hole, insulates=1.3 * conducts)}
            if tubes:
                half = replace(hole, tubes=tubes // 2)
                both = replace(half, insulates=1.3 * conducts)
                cases |= {"every_second_tube": half, "both": both, "both_and_poor_concrete": replace(both, conducts=POOR)}
            rows = {case: found(h) for case, h in cases.items()}
            out |= {f"{name}_{tubes}_tubes.{case}": row for case, row in rows.items()}
            if chosen is None and all(r["hole"] <= NEAR and r["far"] <= general for r in rows.values()):
                chosen = (name, tubes)
    out["rule"] = {"insulation": chosen[0], "tubes": chosen[1]}
    for name, tubes in (("fibre", 16), ("microporous", 4), ("microporous", choices["openings"]["pipe_tubes"])):
        hole, coarse = replace(bare, insulates=INSULATION[name], tubes=tubes), out[f"{name}_{tubes}_tubes.all"]
        wet, dry = (Concrete(replace(hole, tubes=n), hot, (gas, HALL), WATER, FILM) for n in (tubes, 0))
        field = wet.steady()
        face = np.pi * np.diff(wet.edges**2) / (1 / FILM + wet.dz / 2 / hole.conducts)
        lost = float((face * (field[:, 0] - gas)).sum() + (face * (field[:, -1] - HALL)).sum())
        times, seen = dry.warm_up(field, 60 * DAY, 1800.0)
        row = {"finer_cells_change": found(hole, (120, 120))["hole"] - coarse["hole"], "balance": (coarse["heat"] - coarse["to_water"] - lost) / coarse["heat"]}
        row |= {"heat_of_four_pipes": 4 * coarse["heat"], "water_of_four_pipes_for_5_K": 4 * coarse["to_water"] / 4180 / 5}
        for label, limit in (("limit_near_pipes", NEAR), ("short_limit", SHORT)):
            row[f"no_water_hours_to_{label}"] = float(times[np.argmax(seen > limit)] / 3600) if seen.max() > limit else float("inf")
        row |= {f"no_water_after_{h}_h": float(np.interp(3600 * h, times, seen)) for h in (1, 8, 24, 72, 168, 720)}
        row["no_water_at_the_end"] = float(dry.edge(dry.steady()).max())
        worse = [Concrete(replace(hole, tubes=n, insulates=1.3 * hole.insulates), hot, (gas, HALL), WATER, FILM) for n in (tubes, 0)]
        times, seen = worse[1].warm_up(worse[0].steady(), 60 * DAY, 1800.0)
        row["no_water_worse_insulation_hours_to_limit_near_pipes"] = float(times[np.argmax(seen > NEAR)] / 3600)
        row["no_water_worse_insulation_at_the_end"] = float(worse[1].edge(worse[1].steady()).max())
        out[f"checked.{name}_{tubes}_tubes"] = row
    lines = ["# Written by pipe_heat.py. K; W for each hole; kg/s. hole: hottest concrete at the hole; far: hottest 0.3 m and more from it."]
    for key, row in out.items():
        lines += [f"\n[{key}]", *(f"{k} = " + (f'"{v}"' if isinstance(v, str) else f"{v:.5g}") for k, v in row.items())]
    (HERE / "pipe_heat.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(line for line in lines if line))


if __name__ == "__main__":
    main()
