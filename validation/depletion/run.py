"""MSRE salt depletion by MINOR and by OpenMC with the same data. Writes results.toml.

Run in the OpenMC environment (see generate_data.py):

    PYTHONPATH=. python validation/depletion/run.py
"""

from pathlib import Path

from minor.adapters import openmc_depletion
from minor.species import depletion
from minor.species.msre_depletion import load_chain, load_msre_micro, msre_inventory

HERE = Path(__file__).parent
DAY = 86400.0
POWER, DAYS, STEPS = 8e6, 200, 20
REMOVAL = {"Xe": 1e-4, "Kr": 1e-4}  # 1/s
NUCLIDES = ("U235", "U236", "U238", "Np239", "Pu239", "Pu240", "Xe135", "I135", "Sm149",
            "Cs137", "Sr90", "Nd143", "Zr95")


def main():
    case = (load_chain(), load_msre_micro(), msre_inventory(), POWER, DAYS * DAY)
    lines = [
        "# Written by run.py. [MINOR, OpenMC] atoms in the salt, then the relative difference.",
        f"power_W = {POWER}\ndays = {DAYS}\nsteps = {STEPS}",
    ]
    for label, removal in (("kept", None), ("sparged", REMOVAL)):
        ours = depletion.deplete(*case, steps=STEPS, removal=removal)
        theirs = openmc_depletion.deplete(*case, steps=STEPS, removal=removal)
        lines.append(f"\n[{label}]")
        for name in NUCLIDES:
            a, b = ours.salt.get(name, 0.0), theirs.salt.get(name, 0.0)
            lines.append(f"{name} = [{a:.6e}, {b:.6e}, {(a - b) / b:.2e}]")
    (HERE / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
