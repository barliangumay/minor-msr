"""Hot coolant salt in the hall, gas from the off-gas line, a leaking vessel. Writes containment.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/containment.py       under a minute; needs offgas.toml

Targets S1 to S5: docs/design/design-review.md, tenth round.
"""

import math
import tomllib
from pathlib import Path

from as_drawn import build, load_choices

from minor.data.salt import load_salt
from minor.design import containment as c
from minor.design.reference import load_design

HERE = Path(__file__).parent
CURIE = 3.7e10
DISTANCE = 500.0  # m
LEAKS = (0.005, 0.001)  # of the air a day
# half-lives in s, and Sv per Bq s/m^3 in a cloud without end (Federal Guidance Report 12, table III.1)
GASES = {"Kr83_m1": (6588, 1.50e-18), "Kr85_m1": (16128, 7.48e-15), "Kr85": (3.394e8, 1.19e-16), "Kr87": (4578, 4.12e-14), "Kr88": (10224, 1.02e-13), "Xe131_m1": (1.03e6, 3.89e-16),
         "Xe133_m1": (189216, 1.37e-15), "Xe133": (453384, 1.56e-15), "Xe135_m1": (917.4, 2.04e-14), "Xe135": (32904, 1.19e-14), "Xe138": (844.8, 5.77e-14)}
BRICK = 0.3  # W/(m K), insulating brick under the lining of the floor, assumed
DAUGHTER = 2.0  # rubidium-88 behind krypton-88 has a dose of its own; both are taken as one with twice the factor


def hall() -> c.Hall:
    part = load_choices()["containment"]
    return c.Hall(part["radius"], part["height"], part["dome"])


def spills() -> dict[str, dict]:
    salt, loop = load_salt("nabf4_naf_coolant"), load_design()["coolant_loop"]
    hot = load_design()["coolant"]["hot_temperature"]
    volume = tomllib.loads((HERE / "offgas.toml").read_text(encoding="utf-8"))["coolant_loop_alone"]["volume"]
    mass = volume * salt.density(hot)
    given = (salt.liquidus, salt.fusion, salt.heat_capacity(800.0), salt.conductivity(800.0), 1850.0)
    out = {"loop": {"volume": volume, "mass": mass, "hot": hot, "pipe_length": loop["pipe_length"]}}
    for share in (0.0, 0.01, 0.02, 0.05):
        out[f"drops_{share * 100:g}_percent"] = c.spill(hall(), mass, hot, *given, drops=share)
    for thick in (0.05, 0.10, 0.15):
        out[f"brick_{thick * 1e3:g}_mm"] = c.spill(hall(), mass, hot, *given, drops=0.02, brick=thick / BRICK, end=4 * 86400.0, step=2.0)
    out["one_loop_of_two"] = c.spill(hall(), mass / 2, hot, *given, drops=0.02)
    return out


def doses() -> dict[str, dict]:
    found = tomllib.loads((HERE / "offgas.toml").read_text(encoding="utf-8"))
    thin, out = c.thinning(DISTANCE), {"spread": {"seconds_per_m3": c.thinning(DISTANCE)}}
    for part in (("tank", "bed_a"), ("bed_a",), ("tank",)):
        for leak in LEAKS:
            row = {}
            for name, end in (("two_hours", 7200.0), ("thirty_days", 30 * 86400.0)):
                worst = 0.0
                for fissile in ("U235", "Pu239"):
                    activity = {n: sum(found[f"curies_{fissile}"][n][p] for p in part) * CURIE for n in GASES}
                    worst = max(worst, sum(c.leaked(a, math.log(2) / GASES[n][0], leak / 86400, end) * GASES[n][1] * (DAUGHTER if n == "Kr88" else 1) for n, a in activity.items()) * thin)
                row[name] = worst
            out[f"{'_and_'.join(part)}.leak_{leak * 100:g}_percent"] = row
    # valves close at both ends of the tank: only what expands out of it down to the pressure of the hall gets away
    share = 35e3 / (101325.0 + 35e3)
    out["valves_closed"] = {"share_of_the_tank": share} | {k: share * v for k, v in out["tank.leak_0.1_percent"].items()}
    return out


def vessel_leak(gap: float, built: dict | None = None) -> dict[str, float]:
    """Level of the salt when vessel and guard vessel stand full to the same height. Metres over the middle of the core."""
    built, core = built or build(), load_design()["core"]
    size, volumes = built["size"], built["volumes"]
    bottom = -size["end"] - size["head"]
    outer = size["outer"]
    between = math.pi * ((outer + gap) ** 2 - outer**2)
    ring = volumes["standoff"] / (size["end"] * 2)
    core_area = core["salt_fraction"] * math.pi * size["core"] ** 2
    plenum = 0.5 * math.pi * size["core"] ** 2  # half of the plenums is salt

    def salt(level):
        """m^3 under `level` in vessel and gap; the lower head is full of graphite."""
        inside = ring * min(max(level + size["end"], 0), 2 * size["end"])
        inside += volumes.get("groove", 0.0) * min(max(level - size["end"] + size["groove_height"], 0) / size["groove_height"], 1.0)
        inside += core_area * min(max(level + size["core"], 0), 2 * size["core"])
        inside += plenum * (min(max(level + size["core"] + size["plenum"], 0), size["plenum"]) + min(max(level - size["core"], 0), size["plenum"]))
        head = between * size["head"]  # taken as deep as the head all over: too much, so on the safe side
        above = volumes["tubes"] + volumes["heads"] + volumes["pump_bowls"] + volumes["riser"] + volumes["returns"]
        inside += above * min(max(level - size["end"], 0) / (size["surface"] - size["end"]), 1.0)
        return inside + head + between * max(level + size["end"], 0)

    low, high = bottom, size["surface"]
    for _ in range(60):
        level = (low + high) / 2
        low, high = (level, high) if salt(level) < built["fuel_volume"] else (low, level)
    return {"level": level, "top_of_the_core": size["core"], "over_the_core": level - size["core"], "gap_volume_to_the_core_top": between * (size["head"] + size["end"] + size["core"])}


def main():
    part = load_choices()["containment"]
    out = {"hall": {"volume": hall().volume, "floor": hall().floor, "walls": hall().walls}}
    out |= {f"spill.{k}": v for k, v in spills().items()} | {f"dose.{k}": v for k, v in doses().items()}
    round_it, upwards = c.steel_share(1.5 * 100e3, part["radius"], part["wall"])
    out["reinforcement"] = {"round": round_it, "upwards": upwards}
    out |= {f"vessel_leak.gap_{1e3 * g:g}_mm": vessel_leak(g) for g in (load_choices()["guard"]["gap"], 0.10, 0.075, 0.05)}
    lines = ["# Written by containment.py. m, kg, s, K, Pa, Sv."]
    for name, row in out.items():
        lines += [f"\n[{name}]", *(f"{k} = {v:.5g}" for k, v in row.items())]
    (HERE / "containment.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(line for line in lines if line))


if __name__ == "__main__":
    main()
