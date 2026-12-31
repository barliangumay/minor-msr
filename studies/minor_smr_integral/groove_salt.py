"""Salt of the groove and loss of the pipe mouths, taken through the whole design. Writes groove_salt.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/groove_salt.py          under a minute

Needs pipe_mouths.toml and two burnups. Targets V1 to V3: docs/design/design-review.md, twenty-ninth round.
"""

import math
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from decided import limits  # noqa: E402

from minor.design.integral import build, load_choices, work_out  # noqa: E402

BURNUPS = HERE.parent / "minor_smr_burnup"


def fed(name: str) -> tuple[float, float]:
    """m^3 outside the core and kg of uranium fed in 30 years."""
    found = tomllib.loads((BURNUPS / f"{name}.toml").read_text(encoding="utf-8"))
    steps = found["step"]
    return found["design"]["salt_outside"], sum((after["year"] - step["year"]) * step["feed_rate"] for step, after in zip(steps, steps[1:], strict=False))


def main():
    built, choices = build(), load_choices()
    size = built["size"]
    outer = size["reflector"]
    salt = math.pi * (outer**2 - (outer - size["groove_depth"]) ** 2) * size["groove_height"]
    loss = tomllib.loads((HERE / "pipe_mouths.toml").read_text(encoding="utf-8"))["groove_100_mm_along"]["loss"]
    now, checks = work_out(choices, (salt, loss)), limits((salt, loss))
    before = limits()
    (v0, f0), (v1, f1) = fed("long_life_purge10_vessel"), fed("long_life_purge10_vessel2")
    more = (f1 - f0) / (v1 - v0) * salt
    turn = {n: b["fuel_volume"] / b["flow"] for n, b in (("before", built), ("now", now))}
    out = {"salt": salt, "loss": loss, "fuel": now["fuel_volume"], "fuel_before": built["fuel_volume"], "outside": now["outside"], "longer_round": turn["now"] / turn["before"] - 1,
           "pump_head": now["pump_head"], "pump_head_before": built["pump_head"], "first_load": now["fuel_volume"] / built["fuel_volume"] - 1,
           "fed_more": more, "fed_more_share": more / f1, "limits": len(checks), "limits_met": sum(v <= limit for v, limit in checks.values())}
    lines = ["# Written by groove_salt.py. m^3, Pa, m, kg. Shares of the value before.", *(f"{k} = {v if isinstance(v, int) else f'{v:.5g}'}" for k, v in out.items()), "\n[checks]  # value now, value before, limit"]
    lines += [f"{name} = [{value:.5g}, {before[name][0]:.5g}, {limit:.5g}]" for name, (value, limit) in checks.items() if math.isfinite(value)]
    (HERE / "groove_salt.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
