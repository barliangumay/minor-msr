"""The sizing method against the heat exchangers of MSRE, MSDR and MSBR. Writes results.toml.

    uv run python studies/heat_exchangers/run.py
"""

import math
import warnings
from dataclasses import replace
from pathlib import Path

from minor.data.salt import load_salt
from minor.design.exchanger import Stream, load_exchanger, required_area

HERE = Path(__file__).parent
BTU = 5.678263  # W/(m^2 K) in 1 Btu/(h ft^2 F)
GPM = 3.785411784e-3 / 60  # m^3/s
# ORNL-TM-3002, p. 24: eight measurements at a power then taken as 8.0 MW, and the same data with
# the coolant flow that fits 7.34 MW. MW, coolant gpm, Btu/(h ft^2 F)
MEASURED = {"at_8_00_MW": (8.0, 850, 656), "at_7_34_MW": (7.34, 770, 594)}


class Fixed:
    """Salt with the constant properties of ORNL-TM-3002, table IV, in units of the table."""

    def __init__(self, conductivity, viscosity, density, heat_capacity):
        values = (density * 16.018463, viscosity * 4.133789e-4, heat_capacity * 4186.8,
                  conductivity * 1.730735)
        for name, value in zip(("density", "viscosity", "heat_capacity", "conductivity"), values,
                               strict=True):
            setattr(self, name, lambda T, value=value: value)


# "current" column of the table
LATER = Fixed(0.832, 18.7, 141.2, 0.4735), Fixed(0.659, 23.6, 123.1, 0.577)


def designs() -> dict[str, dict[str, float]]:
    """Calculated over reported, for each exchanger."""
    out = {}
    for name in ("msdr", "msre", "msbr"):
        exchanger, tube_side, shell_side, reported = load_exchanger(name)
        found = required_area(exchanger, tube_side, shell_side, reported["fouling"])
        out[name] = {k: found[k] / reported[k] for k in found if k in reported and k != "heat"}
    return out


def measured() -> dict[str, dict[str, float]]:
    """Calculated over measured overall coefficient of the MSRE exchanger, without scale."""
    exchanger = load_exchanger("msre")[0]
    ours = load_salt("msre_fuel"), load_salt("lif_bef2_coolant")
    out = {}
    for case, (power, coolant_gpm, overall) in MEASURED.items():
        out[case] = {}
        for label, (fuel, coolant) in (("data_of_1970", LATER), ("data_of_minor", ours)):
            flows = 1200 * GPM * fuel.density(920.0), coolant_gpm * GPM * coolant.density(845.0)
            hot = Stream(fuel, flows[0], 935.0, 935.0)
            cold = Stream(coolant, flows[1], 825.0, 825.0)
            hot = replace(hot, outlet=935.0 - power * 1e6 / flows[0] / fuel.heat_capacity(920.0))
            cold = replace(cold, outlet=825.0 + power * 1e6 / flows[1] / coolant.heat_capacity(845.0))
            found = required_area(exchanger, cold, hot)["overall"] / BTU
            out[case][label] = found / overall
    return out


def main():
    lines = ["# Written by run.py. Calculated over reported (design) or measured value."]
    for part, table in (("design", designs()), ("measured", measured())):
        for name, row in table.items():
            lines += [f"\n[{part}.{name}]", *(f"{k} = {v:.3f}" for k, v in row.items())]
    (HERE / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    warnings.simplefilter("error")
    assert math.isclose(BTU, 1055.056 / 3600 / 0.09290304 * 1.8, rel_tol=1e-6)
    main()
