"""Burnup of the layout with the gap as downcomer against its targets I1 to I5. Writes third_round.toml. Seconds.

    PYTHONPATH=. uv run python studies/minor_smr_integral/third_round.py

After minor_smr_burnup/run.py, coefficients.py for the years that fall short of I4, and tank.py --burnt. Targets: docs/design/design-review.md.
"""

import importlib.util
import math
import sys
import tomllib
from pathlib import Path

from minor.design import integral
from minor.design.smr import load_limits

HERE = Path(__file__).parent
STUDY = HERE.parent / "minor_smr_burnup"
BEFORE, NOW = "long_life_purge10_vessel2", "long_life_purge10_vessel3"
WARM = (0, 1, 5.5, 16.5, 30)


def read(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def graphite(limits: dict, burnup: Path) -> dict[str, float]:
    spec = importlib.util.spec_from_file_location("review", HERE / "review.py")
    review = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(review)
    return review.graphite(limits, burnup=burnup)


def fed(run: dict) -> float:
    """kg of uranium fed: each rate holds until the next row."""
    steps = run["step"]
    return sum(a["feed_rate"] * (b["year"] - a["year"]) for a, b in zip(steps, steps[1:], strict=False))


def judge() -> dict:
    run, old, tank = read(STUDY / f"{NOW}.toml"), read(STUDY / f"{BEFORE}.toml"), read(HERE / "tank_burnt.toml")
    if tank["burnup"] != NOW:
        raise SystemExit(f"tank_burnt.toml is of {tank['burnup']}, not of {NOW}")
    steps, last = run["step"], run["step"][-1]
    limits = load_limits() | integral.load_choices()["operation"]
    hot = graphite(limits, STUDY / f"{NOW}.toml")
    limit = limits["graphite_temperature_limit"]
    in_tank = max(r[k] + 3 * r[f"{k}_sigma"] for r in tank["year"] for k in ("keff", "keff_cold"))
    slopes = {s["year"]: (s["total_coefficient"], s["total_coefficient_sigma"]) for s in steps if "total_coefficient" in s}
    first = dict(slopes)
    finer = {c["year"]: c["total_coefficient"] for c in read(STUDY / "coefficients.toml")["case"] if c["core"] == NOW}
    slopes |= {year: tuple(value) for year, value in finer.items()}  # years that fell short, with more histories
    away = {year: -value / sigma for year, (value, sigma) in slopes.items()}
    feed, feed_old = fed(run), fed(old)
    weights = [1 / sigma**2 for _, sigma in slopes.values()]
    mean = sum(w * value for w, (value, _) in zip(weights, slopes.values(), strict=True)) / sum(weights)
    return {
        "burnup": NOW, "salt_outside": run["design"]["salt_outside"],
        "keff_end": last["keff"], "keff_end_sigma": last["keff_sigma"], "keff_aim": last["keff_aim"],
        "keff_least": min(s["keff"] for s in steps),
        "graphite_mean": hot["mean"], "graphite_worst_year": hot["worst_year"], "graphite_limit": limit,
        "tank_keff_and_3_sigma": in_tank,
        "coefficient_years": list(slopes), "coefficients": [v for v, _ in slopes.values()],
        "coefficient_sigmas": [s for _, s in slopes.values()], "sigmas_below_zero": [round(a, 2) for a in away.values()],
        "coefficients_of_the_run": [v for v, _ in first.values()], "sigmas_of_the_run": [round(-v / s, 2) for v, s in first.values()],
        "coefficient_mean": mean, "coefficient_mean_sigma": math.sqrt(1 / sum(weights)),
        "uranium_fed": feed, "uranium_fed_before": feed_old, "uranium_ratio": feed / feed_old,
        "I1": last["year"] == 30 and last["keff"] >= last["keff_aim"] - 0.003 and min(s["keff"] for s in steps) >= 1,
        "I2": hot["mean"] <= limit - 10, "I3": in_tank < 0.95,
        "I4": set(WARM) <= set(away) and all(a >= 2 for a in away.values()), "I5": abs(feed / feed_old - 1) <= 0.05,
    }


def text(value) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return "[" + ", ".join(text(v) for v in value) + "]"
    return f'"{value}"' if isinstance(value, str) else f"{value:.6g}"


def main():
    found = judge()
    lines = ["# Written by third_round.py. K, kg, 1/K; I1 to I5: target met.", *(f"{k} = {text(v)}" for k, v in found.items())]
    (HERE / "third_round.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
