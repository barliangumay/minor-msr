"""Lower head, cover, flange, openings and the thinner wall. Writes vessel_ends.toml. Seconds.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/vessel_ends.py

Targets T1 to T7: docs/design/design-review.md, eleventh round.
"""

import math
from pathlib import Path

from as_drawn import build, load_choices

from minor.components.network import GRAVITY
from minor.design import creep
from minor.design import vessel_ends as v

HERE = Path(__file__).parent
HOT, SERVICE, LONG, COVER, FLANGE = 977.6, 850.0, 890.0, 590.0, 700.0  # K: design of the wall, head in operation, wall in operation, cover, flange
DRAINED = 960.0  # K of the head after a drain: graphite at its mean in operation plus what the metals on it add, assumed
ABOVE = 725.0  # K of the wall over the salt, between modules at 800 and guard vessel at 600, by the mean of the fourth powers
FILM = 60.0 + 40.0  # W/(m^2 K), radiation from the wall to both sides, from 13.9 kW/m^2 at 850 K
RING = (0.35, 0.60, 0.20)  # width, height of the flange, arm between vessel wall and support, assumed
STANDING = 6 * 12e3 + 3 * 8e3  # kg of six modules and three pumps with motors on the cover, assumed
YEARS30 = 30 * 365.25 * 24  # h


def main():
    choices, built = load_choices(), build()
    size, vessel = built["size"], choices["vessel"]
    pressure, wall, radius = built["pressure"], size["wall"], size["inner"]
    weld, rust = vessel["weld_efficiency"], vessel["corrosion"]
    masses = built["masses"]
    out = {}
    for depth in (vessel["head_depth_share"], 0.4, 0.5):
        for kelvin in (HOT, SERVICE):
            found = v.dished_head(pressure, radius, depth * radius, creep.allowable(kelvin) * weld)
            out[f"head.depth_{depth * 100:g}_percent.at_{kelvin:.0f}_K"] = found | {"needed": found["needed"] + rust}
    rests = (masses["graphite"] + masses["head_graphite"]) * GRAVITY / math.pi / radius**2 + vessel["gas_pressure"]
    drained = v.dished_head(rests, radius, vessel["head_depth_share"] * radius, creep.allowable(DRAINED) * weld)
    out["head_after_a_drain"] = drained | {"pressure": rests, "needed": drained["needed"] + rust}
    down = STANDING * GRAVITY / math.pi / radius**2
    out["cover"] = {"needed": v.flat_cover(max(vessel["gas_pressure"], down), radius, creep.allowable(COVER)), "weight_as_pressure": down}
    middle = (LONG + ABOVE) / 2
    settle = v.fin(wall, creep.of_table("conductivity", middle), FILM)
    modulus, expansion = 1e9 * creep.of_table("modulus", middle), 1.57e-5
    edge = SERVICE

    def at_salt(x):  # one half of the change on each side of the level
        half = (edge - ABOVE) / 2
        return ABOVE + half * math.exp(-x / settle) if x > 0 else edge - half * math.exp(x / settle)

    def below_flange(x):
        way = min(max(x / 0.8, 0.0), 1.0)
        return ABOVE - way * (ABOVE - 500.0)

    for name, shape, low, high in (("salt_level", at_salt, ABOVE, edge), ("under_the_flange", below_flange, 500.0, ABOVE)):
        found = v.hot_edge(shape, radius, wall, modulus, expansion)
        out[f"edge.{name}"] = found | {"three_times_allowed": 1.5 * (creep.allowable(low) + creep.allowable(high)), "settles_in": settle}
    thin = v.hot_edge(at_salt, radius, 0.040, modulus, expansion)
    out["edge.salt_level_wall_40_mm"] = thin
    hanging = sum(masses[k] for k in ("graphite", "salt", "steel", "head_graphite")) + STANDING
    stress = v.ring_twist(hanging * GRAVITY, size["outer"] + RING[2] / 2, RING[2], RING[0], RING[1])
    out["flange"] = {"hanging": hanging, "stress": stress, "allowed": creep.allowable(FLANGE)}
    needed = out["head.depth_25_percent.at_978_K"]["needed"]
    head = max(wall, math.ceil(needed * 1e3) / 1e3)
    out["opening"] = v.opening(choices["tank"]["line"], head, needed) | {"head_wall": head}
    law = creep.creep_law()
    for name, thick in (("59", 0.059), ("50.8", 0.0508), ("40", 0.040)):
        load = creep.equivalent(pressure * radius / (thick - rust) / weld, built["stresses"]["weight"] * wall / thick + pressure * radius / 2 / (thick - rust) / weld)
        bad = 10 ** (-2 * law.rupture_scatter)
        used = {f"share_30_years_{LONG:.0f}_K": YEARS30 / (law.hours(load, LONG) * bad), f"share_100_h_{HOT:.0f}_K": 100 / (law.hours(load, HOT) * bad)}
        out[f"wall_{name}_mm"] = {"load": float(load), "allowed_long": creep.allowable(LONG) * weld, "allowed_hot": creep.allowable(HOT) * weld} | {k: float(x) for k, x in used.items()}
    lines = ["# Written by vessel_ends.py. m, kg, K, Pa, m^2."]
    for name, row in out.items():
        lines += [f"\n[{name}]", *(f"{k} = {x:.5g}" for k, x in row.items())]
    text = "\n".join(lines).replace("wall_50.8_mm", "wall_51_mm")
    (HERE / "vessel_ends.toml").write_text(text + "\n", encoding="utf-8")
    print("\n".join(line for line in text.splitlines() if line))


if __name__ == "__main__":
    main()
