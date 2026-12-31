"""Cores with room for error in the graphite temperature. Writes cores.toml.

    PYTHONPATH=. uv run python studies/minor_smr_burnup/cores.py

The search of studies/minor_smr_optimisation on the same OpenMC samples, but the graphite has to
stay below its limit also with `temperature_margin` added. run.py burns the three picks.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "minor_smr_optimisation"))
from run import NAMES, SHOWN, Neutronics, at_range_end, front_of, pick, search  # noqa: E402
from sample import load_samples  # noqa: E402

from minor.design.smr import load_limits, target_keff, temperature_margin  # noqa: E402

DOUBTS = ("salt_conductivity_doubt", "graphite_conductivity_doubt", "channel_flow_doubt",
          "power_peak_doubt")


def cores(neutronics: Neutronics, limits: dict) -> tuple[dict, int]:
    """The three picks, each with its margin, and how many designs meet all limits with it."""
    everything, masks = search(neutronics, limits)
    good = np.logical_and.reduce(list(masks.values()))
    allowed = {n: v[good] for n, v in everything.items()}
    allowed["temperature_margin"] = temperature_margin(
        {n: allowed[n] for n in NAMES}, allowed, limits)
    cool = (allowed["graphite_temperature"] + allowed["temperature_margin"]
            <= limits["graphite_temperature_limit"])
    allowed = {n: v[cool] for n, v in allowed.items()}
    keep = front_of(allowed)
    return pick({n: v[keep] for n, v in allowed.items()}), int(cool.sum())


def main():
    limits, neutronics = load_limits(), Neutronics(load_samples())
    chosen, count = cores(neutronics, limits)
    lines = ["# Written by cores.py. cm, m^3, MW/m^3, kg, years, K, m/s, 1/K.",
             f"target_keff = {target_keff(limits):.4f}\ndesigns_within_limits = {count}"]
    none = dict.fromkeys(DOUBTS, 0.0)
    for name, row in chosen.items():
        design = {n: np.array([row[n]]) for n in NAMES}
        alone = {n: float(temperature_margin(design, neutronics(design),
                                             limits | none | {n: limits[n]})[0]) for n in DOUBTS}
        lines += [f"\n[design.{name}]", *(f"{n} = {row[n]:.4g}" for n in SHOWN),
                  f"temperature_margin = {row['temperature_margin']:.3g}",
                  f"at_range_end = {at_range_end(neutronics, row)}".replace("'", '"'),
                  f"\n[doubt.{name}]  # K, one at a time", *(f"{n} = {v:.3g}" for n, v in alone.items())]
    (HERE / "cores.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
