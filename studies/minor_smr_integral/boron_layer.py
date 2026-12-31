"""Does a layer of boron carbide on the reflector keep thermal neutrons off the vessel? Writes boron_layer.toml. OpenMC.

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/boron_layer.py

Target H6 of docs/design/design-review.md. The gap at the wall is the hot one of internals.py for 4 mm when cold.
"""

import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from surroundings import outside

HERE = Path(__file__).parent
LAYERS = (0.0, 0.003, 0.010)  # m
KEPT = ("keff", "keff_error", "vessel_thermal_flux", "vessel_thermal_error", "vessel_fast_flux", "vessel_fast_error", "vessel_heat_inside_W_cm3",
        "vessel_heat_mean_W_cm3", "vessel_heat_kW", "guard_heat_kW", "concrete_heat_kW", "carbon14_GBq_a_year", "tritium_Ci_a_day")


def main():
    gaps = tomllib.loads((HERE / "internals.toml").read_text(encoding="utf-8"))["gap"]
    gap = next(g["hot"] for g in gaps if g["expansion"] == "used" and g["cold"] == 0.004)
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(outside, [gap] * 3, LAYERS))
    lines = ["# Written by boron_layer.py. OpenMC, fresh salt. Fluxes per cm2 and s, errors relative.", f"gap = {gap:.5g}"]
    for layer, row in zip(LAYERS, rows, strict=True):
        lines += ["[[case]]", f"layer = {layer}", *(f"{k} = {row[k]:.5g}" for k in KEPT)]
        if layer:
            share, change = row["vessel_thermal_flux"] / rows[0]["vessel_thermal_flux"], 1e5 * (row["keff"] - rows[0]["keff"])
            lines += [f"thermal_share = {share:.4g}", f"keff_change_pcm = {change:.4g}", f"H6 = {str(share <= 0.1 and abs(change) <= 300).lower()}"]
    (HERE / "boron_layer.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
