"""How much salt to replace a year: uranium, discarded salt, limits and cost of five rates beside the 10 % in use. Writes purge.toml.

    PYTHONPATH=. python studies/minor_smr_burnup/purge.py        a second; needs the burnups below, each about an hour or two

    run.py --vessel --tag 3 [--purge 0.05 | 0.075 | 0.1 | 0.15 | 0.2] long_life, and --purge 0.1 --seed 1
    coefficients.py long_life_purge5_vessel3 and long_life_purge10_vessel3: keff and coefficients with more neutrons

Money only ranks the rates: no interest, no plant, no handling, and no surcharge for enrichment over 5 %. Nobody has a price for the
disposal of fluoride salt, so the result is the price at which two rates cost the same. Targets H1 to H4 and the rule for the choice:
docs/design/design-review.md, round 37.
"""

import math
import tomllib
from itertools import pairwise
from pathlib import Path

from minor.design.burnup import fuel_data

HERE = Path(__file__).parent
RATES = (0, 5, 7.5, 10, 15, 20)  # % of the salt a year
NOW, AGAIN = 10, "long_life_purge10_vessel3_seed1"
LONG, BELOW, MISSED, SEEN = 30, 0.005, 0.01, 8 / 3.3  # years; of keff; error of an account of plutonium; kg of error that still shows 8 kg
NATURAL, TAILS = 0.00711, 0.0025  # weight fractions of uranium-235, as in waste.py
# USD per kg of natural uranium: 86.36 USD per lb of U3O8, spot, end of July 2026 (Cameco). USD per SWU: mean paid in the US in 2025 (EIA).
ORE, WORK = 86.36 / 0.45359 / 0.848, 108.70
LITHIUM = ("ornl_1971", "berkeley_goal", "china_2010")  # prices in lithium_price.toml, money of different years
CHEAPER = 0.05  # a new rate has to save this share


def read(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def name(rate: float) -> str:
    return f"long_life{f'_purge{rate:g}' if rate else ''}_vessel3"


def value(x: float) -> float:
    return (1 - 2 * x) * math.log((1 - x) / x)


def price_of_uranium(enrichment: float) -> float:
    """USD per kg of uranium of this enrichment."""
    ore = (enrichment - TAILS) / (NATURAL - TAILS)
    work = value(enrichment) + (ore - 1) * value(TAILS) - ore * value(NATURAL)
    return ore * ORE + work * WORK


def amounts(found: dict, rate: float, filling: float, lithium: float) -> dict[str, float]:
    """Of the whole run. `filling`: m^3 in the reactor; `lithium`: kg in the first load."""
    steps, data = found["step"], fuel_data()
    fed = sum(a["feed_rate"] * (b["year"] - a["year"]) for a, b in pairwise(steps))
    moles, molar = fed / 0.238, data["molar_volume"](911.0)
    with_feed = (1 - data["feed_uranium_fraction"]) / data["feed_uranium_fraction"] * moles  # mol of LiF
    years = steps[-1]["year"]
    purged = rate / 100 * years
    gone = purged * filling + (moles * molar["UF4"] + with_feed * molar["LiF"]) * 1e-6
    warm = [s for s in steps if "total_coefficient" in s]
    return {
        "years": years, "keff_at_the_end": steps[-1]["keff"], "keff_error": steps[-1]["keff_sigma"], "keff_aim": steps[-1]["keff_aim"],
        "uranium_fed": fed, "uranium_discarded": sum(s.get("discarded_heavy", 0.0) for s in steps),
        "salt_discarded": gone, "salt_with_the_last_filling": gone + filling,
        "lithium": lithium * (1 + purged) + with_feed * 7.016e-3,
        "trifluorides": max(s["trifluoride_fraction"] for s in steps), "plutonium": max(s["plutonium"] for s in steps),
        "power_peak": max(s["power_peak"] for s in steps),
        "salt_coefficient_two_errors_up": max(s["salt_coefficient"] + 2 * s["salt_coefficient_sigma"] for s in warm),
        "total_coefficient_two_errors_up": max(s["total_coefficient"] + 2 * s["total_coefficient_sigma"] for s in warm),
        "lithium_6_times_flux": sum((a["li6"] * a["flux"]) * (b["year"] - a["year"]) for a, b in pairwise(steps)) / years,
    }


def finer(row: dict, cases: list[dict]) -> dict:
    """The row with the runs of coefficients.py, three times the neutrons and new seeds, where they exist at every age."""
    if not cases:
        return row
    for name in ("salt", "total"):
        row = row | {f"{name}_coefficient_two_errors_up": max(c[f"{name}_coefficient"][0] + 2 * c[f"{name}_coefficient"][1] for c in cases)}
    last = max(cases, key=lambda c: c["year"])
    if "cold_keff" in last and last["year"] == row["years"]:
        row = row | dict(zip(("keff_at_the_end", "keff_error"), last["cold_keff"], strict=True))
    return row | {"more_neutrons": True}


def met(row: dict) -> dict[str, bool]:
    return {
        "H1": row["years"] == LONG and row["keff_at_the_end"] >= row["keff_aim"] - BELOW,
        "H2": row["trifluorides"] <= fuel_data()["trifluoride_limit"],
        "H3": row["total_coefficient_two_errors_up"] < 0,
        "H4": row["plutonium"] * MISSED <= SEEN,
    }


def dropped(rows: dict[float, dict], chance: float) -> set[float]:
    """Rates that need more uranium and leave more salt than another one, chance allowed for."""
    return {a for a in rows for b in rows if rows[a]["uranium_fed"] > rows[b]["uranium_fed"] + chance and rows[a]["salt_discarded"] > rows[b]["salt_discarded"]}


def same_cost(rows: dict, cost: dict, a: float, b: float) -> float:
    """USD per m^3 of discarded salt at which rates a and b cost the same; negative: one is cheaper at any price."""
    return (cost[b] - cost[a]) / (rows[a]["salt_discarded"] - rows[b]["salt_discarded"])


def main():
    prices = read(HERE / "lithium_price.toml")
    filling = read(HERE.parent / "minor_smr_integral" / "waste.toml")["amounts"]["filling_m3"]
    burnups = {r: read(HERE / f"{name(r)}.toml") for r in RATES}
    rows = {r: amounts(b, r, filling, prices["lithium"]["first_load"]) for r, b in burnups.items()}
    cases = read(HERE / "coefficients.toml")["case"]
    rows = {r: finer(row, [c for c in cases if c["core"] == name(r)]) for r, row in rows.items()}
    again = amounts(read(HERE / f"{AGAIN}.toml"), NOW, filling, prices["lithium"]["first_load"])
    chance = abs(again["uranium_fed"] - rows[NOW]["uranium_fed"])
    targets = {r: met(row) for r, row in rows.items()}
    allowed = {r: rows[r] for r in RATES if all(targets[r][t] for t in ("H1", "H2", "H3"))}
    left = [r for r in allowed if r not in dropped(allowed, chance)]
    first = burnups[NOW]["step"][0]
    start = first["uranium"] * price_of_uranium(first["enrichment"])
    fresh = price_of_uranium(fuel_data()["feed_enrichment"])

    out = {"chance": {"uranium_fed": again["uranium_fed"], "difference": chance, "keff_at_the_end": again["keff_at_the_end"], "total_coefficient_two_errors_up": again["total_coefficient_two_errors_up"]},
           "price": {"uranium_of_the_feed": fresh, "first_load": start / 1e6}}
    for r, row in rows.items():
        out[f"rate.{r:g}"] = row | targets[r] | {"allowed": r in allowed, "left": r in left}
    cheaper = {r: True for r in left if r != NOW}
    for source in LITHIUM:
        per_kg = prices[source]["purer_per_kg"]
        cost = {r: start + row["uranium_fed"] * fresh + row["lithium"] * per_kg for r, row in rows.items()}
        disposal = (rows[NOW]["uranium_fed"] * fresh + start) / rows[NOW]["salt_discarded"]  # as much for disposal as for uranium at 10 %
        whole = {r: cost[r] + disposal * rows[r]["salt_discarded"] for r in rows}
        out[f"cost.{source}"] = {"lithium_per_kg": per_kg, "disposal_as_dear_as_uranium_per_m3": disposal / 1e6,
                                 **{f"without_disposal_{r:g}": c / 1e6 for r, c in cost.items()}, **{f"with_disposal_{r:g}": c / 1e6 for r, c in whole.items()},
                                 **{f"same_cost_{a:g}_and_{b:g}_per_m3": same_cost(rows, cost, a, b) / 1e6 for a, b in pairwise(RATES)}}
        for r in cheaper:
            cheaper[r] &= all(c[r] <= (1 - CHEAPER) * c[NOW] for c in (cost, whole))
    better = [r for r in cheaper if cheaper[r]]
    chosen = min(better, key=lambda r: rows[r]["uranium_fed"]) if better else NOW
    out["choice"] = {"left": left, "cheaper_at_every_price": better, "rate": chosen}

    lines = ["# Written by purge.py. kg, m^3, 1/K, million USD; rate: % of the salt a year; H1 to H4: target met."]
    for table, row in out.items():
        lines.append("\n[" + ".".join(f'"{p}"' if p[0].isdigit() else p for p in table.split(".", 1)) + "]")
        for k, v in row.items():
            lines.append(f'"{k}" = ' + (str(v).lower() if isinstance(v, bool) else str(v) if isinstance(v, list) else f"{v:.5g}"))
    (HERE / "purge.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
