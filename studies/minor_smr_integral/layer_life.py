"""Thirty years of the boron carbide on the reflector, and the neutrons it cannot stop. Writes layer_life.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/layer_life.py

Seconds. Reads internals.toml and boron_layer.toml. Estimates by hand with the fluxes of fresh salt.
"""

import math
import tomllib
from pathlib import Path

from minor.design.integral import build, load_operation
from minor.design.internals import boron_use, delayed_flux

HERE = Path(__file__).parent
YEARS, FILLED = 30, 0.7  # at full power; solid share of the layer as in surroundings.py
POWER = 273e6  # W
FRACTION = 0.0054  # delayed neutrons, minor_smr_design.toml, year 16.5


def read(name):
    return tomllib.loads((HERE / name).read_text(encoding="utf-8"))


def main():
    module, cold = build(), load_operation()["inlet_temperature"]
    gap = next(g for g in read("internals.toml")["gap"] if g["expansion"] == "used" and g["cold"] == 0.004)
    cases = {c["layer"]: c for c in read("boron_layer.toml")["case"]}
    seconds = YEARS * 365.25 * 86400
    total = module["fuel_volume"] - module["outside"] + gap["outside_with_ring"]
    area = 2 * math.pi * (module["size"]["reflector"] + gap["hot"]) * 2 * module["size"]["end"]
    late = delayed_flux(POWER, FRACTION, gap["ring_volume"] / total, area)
    lines = ["# Written by layer_life.py. Pairs are low and high. Fluxes per cm2 and s, fluence per cm2, Pa."]
    for layer in (0.003, 0.010):
        use = boron_use(cases[0.0]["vessel_thermal_flux"], seconds, layer, FILLED, cold)
        lines += ["[[layer]]", f"thickness = {layer}", *(f"{k} = [{a:.4g}, {b:.4g}]" for k, (a, b) in use.items())]
    fast = cases[0.003]["vessel_fast_flux"]
    lines += ["[wall]", f"delayed_flux = {late:.4g}", f"fast_flux_left = {fast:.4g}", f"fast_fluence = {(late + fast) * seconds:.4g}",
              f"fast_fluence_without_layer = {cases[0.0]['vessel_fast_flux'] * seconds:.4g}",
              f"thermal_fluence = {cases[0.003]['vessel_thermal_flux'] * seconds:.4g}"]
    (HERE / "layer_life.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
