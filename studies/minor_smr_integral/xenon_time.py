"""What it costs that bubbles take xenon out of the fuel slower than the burnup took for granted. Writes xenon_time.toml.

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/xenon_time.py          some seconds; needs OpenMC for its decay chain

First order: atoms of krypton and xenon in the salt of the burnup go with 1 / (1/removal + decay + capture), and their captures
count against the neutrons that fission gives. The flux is that of the salt with the first removal time.
"""

import math
import os
import pickle
import re
from pathlib import Path

import openmc.deplete

from minor.data.fission import ELECTRONVOLT
from minor.design.smr import load_limits

HERE = Path(__file__).parent
BURNUP, TOOK, FOUND = "long_life_purge10_vessel2", 50.0, 208.0
NEUTRONS = {"U": 2.43, "Pu": 2.88}  # per thermal fission


def main():
    chain = openmc.deplete.Chain.from_xml(os.environ["OPENMC_CHAIN_FILE"])
    states = pickle.loads((HERE.parent / "minor_smr_burnup" / "work" / f"{BURNUP}.pickle").read_bytes())[1]
    lines = [f"# Written by xenon_time.py. pcm of all krypton and xenon at a removal time of {TOOK:g} s (as burnt) and at others.", f"found = {FOUND:g}"]
    for state in states:
        if state["year"] not in (1, 5.5, 16.5, 30):
            continue
        salt, rates = state["salt"], state["rates"]
        micro = rates.micro(rates.ratio(salt))
        element = lambda n: re.match("[A-Z][a-z]?", n)[0]  # noqa: E731
        fission = sum(s * salt.get(n, 0.0) for (n, kind), s in micro.items() if kind == "fission")
        born = sum(s * salt.get(n, 0.0) * NEUTRONS.get(element(n), 2.9) for (n, kind), s in micro.items() if kind == "fission")
        flux = load_limits()["thermal_power"] / (200e6 * ELECTRONVOLT) / fission  # in the unit that goes with these cross sections
        row = {}
        for time in (TOOK, 100.0, FOUND, 406.0):
            row[time] = 0.0
            for (name, kind), sigma in micro.items():
                if element(name) in ("Kr", "Xe") and kind == "(n,gamma)":
                    half = chain[name].half_life if name in chain else None
                    other = (math.log(2) / half if half else 0.0) + sigma * flux
                    row[time] += 1e5 * sigma * salt.get(name, 0.0) * (1 / TOOK + other) / (1 / time + other) / born
        xenon = micro[("Xe135", "(n,gamma)")] * flux
        lines += [f"\n[year_{state['year']}]", *(f"at_{t:g}_s = {v:.4g}" for t, v in row.items()), f"xenon_135_captures_per_s = {xenon:.4g}", f"cost = {row[TOOK] - row[FOUND]:.4g}"]
    (HERE / "xenon_time.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
