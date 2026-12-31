"""Four gas coolers in the plant that runs at full power: one or two lost, and a hot day. Writes fourth_cooler.toml.

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/fourth_cooler.py       a minute; needs OpenMC, which offgas.py loads

The gas of the vessel and of the drain tank mixes before the coolers, as in cooler_lost.py. Shafts for eight streams are checked for room.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

from cooler_lost import mixed  # noqa: E402

from minor.design.integral import build, build_cooler, load_choices  # noqa: E402

HERE = Path(__file__).parent
HOT_DAY = 323.15  # K outside, as in review.py


def main():
    choices, size = load_choices(), build()["size"]
    lines = ["# Written by fourth_cooler.py. Gas after the coolers at full power, K; degrees.", "", f"limit = {choices['concrete']['temperature_limit']}"]
    for working in (4, 3, 2):
        case = copy.deepcopy(choices)
        case["air"]["stacks"] = working
        hot, flow = mixed(working, case)
        lines += [f"\n[working_{working}]", f"gas_before = {hot:.5g}", f"flow = {flow:.4g}"]
        for name, outside in (("design_day", case["air"]["inlet"]), ("hot_day", HOT_DAY)):
            case["air"]["inlet"] = outside
            lines.append(f"gas_{name} = {build_cooler(case).cool(hot, flow)['gas_outlet']:.5g}")
    shaft_in = size["pit"] + 0.7
    inner = shaft_in + size["shaft_depth"] + 0.45  # as in integral.js
    lines += ["\n[room]", f"cooler = {2 * math.degrees(math.atan(size['cooler_depth'] / 2 / inner)):.4g}", f"shaft = {2 * math.degrees(math.atan(size['shaft_width'] / 2 / shaft_in)):.4g}"]
    (HERE / "fourth_cooler.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
