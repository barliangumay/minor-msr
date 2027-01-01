"""Share of UF3, beryllium, chromium lost in 30 years. Writes corrosion_study.toml. Seconds; needs OpenMC for its decay chain.

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/corrosion_study.py

Targets B1 to B3: docs/design/design-review.md, eighteenth round.
"""

import os
import pickle
import re
import sys
import tomllib
from pathlib import Path

import numpy as np
import openmc.deplete
from openmc.deplete.cram import CRAM48
from scipy.sparse import csc_matrix

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from offgas import METAL_TIME  # noqa: E402

from minor.data.fission import ELECTRONVOLT  # noqa: E402
from minor.design import corrosion  # noqa: E402
from minor.design.integral import load_operation  # noqa: E402
from minor.design.smr import load_limits  # noqa: E402

AVOGADRO, YEAR = 6.02214e23, 365.25 * 86400
FIRST, LAST = 0.02, 0.002  # UF3 over all uranium
MSRE_GRADIENT, MSRE_EQUIVALENT, MSRE_HOURS, MSRE = 2 * 25.4e-6, 0.2 * 25.4e-6, 22000, 922.0  # ORNL-4541: 2 and 0.2 mil at 1200 F


def main():
    limits = load_limits()
    fissions = limits["thermal_power"] / (200e6 * ELECTRONVOLT)
    slow = tomllib.loads((HERE / "offgas.toml").read_text(encoding="utf-8"))["bubbles"]["void_0.5_side_20"]
    states = pickle.loads((HERE.parent / "minor_smr_burnup" / "work" / "long_life_purge10_vessel3.pickle").read_bytes())[1]
    out = {}
    whole = openmc.deplete.Chain.from_xml(os.environ["OPENMC_CHAIN_FILE"])
    index = {n.name: i for i, n in enumerate(whole.nuclides)}
    element = np.array([re.match("[A-Z][a-z]?", n)[0] for n in index])
    gas, metal = np.isin(element, ("Kr", "Xe")), np.isin(element, ("Nb", "Mo", "Tc", "Ru", "Rh", "Te"))
    # all that one second of fission makes, after a year; gas and noble metals leave early
    matrix = np.zeros((len(index), len(index)))
    for i, nuclide in enumerate(whole.nuclides):
        if nuclide.half_life:
            rate = np.log(2) / nuclide.half_life
            matrix[i, i] -= rate
            for mode in nuclide.decay_modes:
                if mode.target in index:
                    matrix[index[mode.target], i] += rate * mode.branching_ratio
    uranium = {s["year"]: sum(v for n, v in s["salt"].items() if n.startswith("U2")) / AVOGADRO for s in states}
    for fissile in ("U235", "Pu239"):
        data = whole[fissile].yield_data
        first = data[min(data.energies)]
        atoms = np.zeros(len(index))
        for name, value in zip(first.products, first.yields, strict=True):
            if name in index:
                atoms[index[name]] += value
        remove = np.diag(gas / slow + metal / METAL_TIME)
        for seconds in (3600.0, 86400.0, 30 * 86400.0, YEAR):
            atoms = CRAM48(csc_matrix(matrix - remove), atoms, seconds)
        left = {e: float(atoms[element == e].sum()) for e in set(element)}
        free = corrosion.freed(left, 4 if fissile == "U235" else 3)
        a_day = free * fissions / AVOGADRO * 86400
        out[fissile] = {"atoms_left_in_the_salt": sum(left.values()), "fluorine_free_per_fission": free, "mol_a_day": a_day, "days_from_2_to_0.2_percent_year_0": (FIRST - LAST) * uranium[0] / a_day,
                        "days_from_2_to_0.2_percent_year_30": (FIRST - LAST) * uranium[30] / a_day, "beryllium_kg_a_year": a_day / 2 * 9.0122e-3 * 365.25 * limits["capacity_factor"],
                        "uranium_metal_kg_a_year_instead": a_day / 3 * 0.238 * 365.25 * limits["capacity_factor"]}
    out["uranium_mol"] = {"year_0": uranium[0], "year_30": uranium[30]}
    life = 30 * YEAR * limits["capacity_factor"]
    for name, kelvin in (("outlet", load_operation()["outlet_temperature"]), ("inlet", load_operation()["inlet_temperature"])):
        found = corrosion.stripped(kelvin, life)
        more = found["equivalent"] / corrosion.stripped(MSRE, MSRE_HOURS * 3600)["equivalent"]
        out[f"chromium_{name}"] = found | {"equivalent_scaled_from_the_msre": MSRE_EQUIVALENT * more, "gradient_scaled_from_the_msre": MSRE_GRADIENT * more}
    lines = ["# Written by corrosion_study.py. mol, days, kg, m."]
    for name, row in out.items():
        lines += [f"\n[{name}]", *(f'"{k}" = {v:.5g}' for k, v in row.items())]
    (HERE / "corrosion_study.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
