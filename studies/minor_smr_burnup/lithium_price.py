"""What lithium for MINOR-SMR costs at published prices, and what a fifth of the lithium-6 adds. Writes lithium_price.toml.

    PYTHONPATH=. python studies/minor_smr_burnup/lithium_price.py        a second

Mass from the lithium-6 of the first load in the burnup run. No price for 99.999 % was found, so the price of each source is
scaled with the separative work per kg of product. That holds for large plants of one kind and is an assumption here.
"""

import math
import tomllib
from pathlib import Path

HERE = Path(__file__).parent
NATURAL, BEFORE, AFTER = 0.0759, 5e-5, 1e-5  # share of the atoms that is lithium-6
TAILS = (0.15, 0.30)  # lithium-6 in what the plant gives back, assumed
PURGE, YEARS = 0.1, 30  # share of the salt replaced a year
# USD per kg of lithium, share of lithium-6 it was given for, year of the money
PRICES = {
    "ornl_1971": (120.0, 5e-5, 1971),  # ORNL-4541: 55 USD per lb, in large amounts
    "berkeley_goal": (500.0, 5e-5, 2012),  # Ault et al. 2012: what salt cooled reactors could pay, not an offer
    "china_2010": (15000.0, 1e-4, 2010),  # the same report: estimate for 99.99 %
}


def value(x: float) -> float:
    return (1 - 2 * x) * math.log((1 - x) / x)


def work(product: float, tails: float) -> float:
    """Separative work in kg per kg of lithium with `product` of lithium-6."""
    feed = (tails - product) / (tails - NATURAL)
    return value(product) + (feed - 1) * value(tails) - feed * value(NATURAL)


def main():
    first = tomllib.loads((HERE / "purer_lithium.toml").read_text(encoding="utf-8"))["thirty_years"]["first_lithium_6"]
    mass = first / AFTER / 6.02214e23 * 7.016 / 1000
    total = mass * (1 + PURGE * YEARS)
    lines = ["# Written by lithium_price.py. kg, million USD of the year of each source.", "\n[lithium]", f"first_load = {mass:.5g}", f"thirty_years = {total:.5g}"]
    for name, (price, purity, year) in PRICES.items():
        ratio = {x: [work(x, t) / work(purity, t) for t in TAILS] for x in (BEFORE, AFTER)}
        lines += [f"\n[{name}]", f"price = {price:g}", f"year = {year}"]
        for label, x in (("before", BEFORE), ("purer", AFTER)):
            per_kg = price * sum(ratio[x]) / len(TAILS)
            lines += [f"{label}_per_kg = {per_kg:.4g}", f"{label}_first_load = {per_kg * mass / 1e6:.3g}", f"{label}_thirty_years = {per_kg * total / 1e6:.3g}"]
        lines.append(f"purer_over_before = [{', '.join(f'{b / a:.3f}' for a, b in zip(ratio[BEFORE], ratio[AFTER], strict=True))}]")
    (HERE / "lithium_price.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
