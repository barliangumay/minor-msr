"""The layout after the decisions of 31 December 2026, held against the limits that led to them. Writes decided.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/decided.py          about 20 s

The studies of the eighth to eighteenth round look at the layout as it was drawn before (`as_drawn.py`). Here the changed layout
goes through the same formulas, so that no change breaks what was met without it.
"""

import copy
import math
import warnings
from pathlib import Path

import containment
import earthquake_study

from minor.design import creep, vessel_ends
from minor.design.integral import load_choices, load_week, week_checks, work_out

HERE = Path(__file__).parent
HOT = 977.6  # K, as in vessel_ends.py


def limits(choices: dict | None = None) -> dict[str, tuple[float, float]]:
    """{name: (value, limit)}. `choices`: another layout than that of the design file; its week without power then comes from the quick model."""
    warnings.simplefilter("ignore")
    as_built = choices is None
    choices = choices or load_choices()
    built = work_out(choices)
    size, vessel = built["size"], choices["vessel"]
    out = {name: pair for name, pair in built["checks"].items()}

    less = copy.deepcopy(choices)
    less["air"]["stacks"] -= 1
    lost = work_out(less)["checks"]
    out |= {f"{name}_one_cooler_lost": lost[name] for name in ("graphite_without_power", "wall_without_power", "concrete_warm", "tank_temperature")}
    if as_built:  # one of two coolant loops alive (week.py); with a gas cooler lost, 10 % more decay heat too
        week = load_week()
        out |= week_checks(week["plain"], built["checks"]) | {f"{name}_one_cooler_lost": pair for name, pair in week_checks(week["fault"], built["checks"]).items()}

    head = vessel_ends.dished_head(built["pressure"], size["inner"], size["head"], creep.allowable(HOT) * vessel["weld_efficiency"])
    out["lower_head"] = (head["needed"] + vessel["corrosion"], size["head_wall"])

    shaken = earthquake_study.work(built, choices)
    out |= {"wave_in_the_tank": (shaken["tank"]["wave"], shaken["tank"]["free"]), "held_graphite_in_the_earthquake": (shaken["graphite"]["stress"], vessel["allowable_stress"]),
            "vessel_in_the_earthquake": (shaken["vessel"]["sum"], shaken["vessel"]["allowed_1.5"]), "way_of_the_foot": (shaken["vessel"]["way_of_the_foot"], choices["guard"]["gap"]),
            "module_in_the_earthquake": (shaken["module_hung_from_its_shell"]["stress"], shaken["module_hung_from_its_shell"]["allowed_1.5"])}

    leak = containment.vessel_leak(choices["guard"]["gap"], built)
    out["core_covered_after_a_vessel_leak"] = (leak["top_of_the_core"], leak["level"])

    return out


def main():
    out = limits()
    lines = ["# Written by decided.py. Value and limit, both in SI units; met: the value is not over the limit."]
    lines += [f"{name} = {{ value = {value:.5g}, limit = {limit:.5g}, met = {str(value <= limit).lower()} }}" for name, (value, limit) in out.items() if math.isfinite(value)]
    (HERE / "decided.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
