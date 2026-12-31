"""First estimates by hand of what the layout in one vessel had not calculated. Writes gaps.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/gaps.py

Needs surroundings.toml. A second or two. Only good enough to say what has to be calculated properly.
"""

import math
import tomllib
from pathlib import Path

from review import changed

from minor.adapters.openmc_msre import load_spec
from minor.data.salt import load_salt
from minor.design.circuit import GRAVITY, streams
from minor.design.integral import GRAPHITE_DENSITY, STEEL, work_out
from minor.design.reference import HASTELLOY, load_circuit
from minor.design.smr import target_keff

HERE = Path(__file__).parent
BURNUP = HERE.parent / "minor_smr_burnup" / "long_life_purge10_vessel.toml"
YEAR = 365.25 * 86400
MEAN_MASS = 61.5  # g/mol, Hastelloy N
ROOM = 294.0  # K, at which parts are measured
# Hastelloy N near 900 K and nuclear graphite: rounded values from memory, to be replaced by sourced ones in D4
EXPANSION, YOUNG, POISSON = 1.4e-5, 1.75e11, 0.3
EXPANSION_GRAPHITE = 4.5e-6
STROUHAL = 0.4  # of a tube bank, assumed upper value
SIDEWAYS = 0.3  # g


def rods(found: dict, limits: dict) -> dict:
    """What rods have to hold, pcm. The bare model is critical at `target_keff` when xenon is there."""
    warm, cold = found["warm"][0], found["cold"][0]
    aim = target_keff(limits)
    swing = 1e5 * (1 / warm - 1 / cold)
    need = swing + 1e5 * limits["xenon_reserve"] / aim**2 + 1000
    out = {"cooling_900_to_823_K": swing, "xenon": 1e5 * limits["xenon_reserve"] / aim**2, "margin": 1000.0, "need": need}
    for name in ("cold_3_rods", "cold_6_rods", "cold_6_rods_one_stuck"):
        out[f"worth_{name[5:]}"] = 1e5 * (1 / found[name][0] - 1 / cold)
    return out


def main():
    choices, limits = changed({})  # the design as it was when these estimates were made
    module = work_out(choices)
    size, coil, salt = module["size"], module["coil"], load_salt("msre_fuel")
    far = tomllib.loads((HERE / "surroundings.toml").read_text(encoding="utf-8"))
    allowed, cold = choices["vessel"]["allowable_stress"], limits["inlet_temperature"]
    result = {"rods": rods(far["rods"], limits)}

    # vessel wall: heated inside by radiation and by the salt, cooled outside; the heat made in it is taken as if at the inside
    wall, area = size["wall"], module["air"]["heat"] / (2 * math.pi * size["outer"] * 2 * size["end"] + math.pi * size["outer"] ** 2)
    heat = far["outside"]["vessel_heat_mean_W_cm3"] * 1e6
    def stress(rise):
        return EXPANSION * YOUNG * rise / 2 / (1 - POISSON)
    lost, made = area * wall / HASTELLOY, heat * wall**2 / 2 / HASTELLOY
    result["vessel_wall"] = {"heat_flux_out_W_m2": area, "rise_from_heat_loss": lost, "rise_from_radiation": made,
                             "stress_heat_loss_MPa": stress(lost) / 1e6, "stress_radiation_MPa": stress(made) / 1e6, "allowable_MPa": allowed / 1e6}

    # hot sizes: the metal grows more than the graphite
    warmer = cold - ROOM
    wider = size["reflector"] * (EXPANSION - EXPANSION_GRAPHITE) * warmer
    taller = 2 * size["end"] * (EXPANSION - EXPANSION_GRAPHITE) * warmer
    gap = choices["vessel"]["standoff"]
    more = math.pi * ((size["reflector"] + gap + wider) ** 2 - (size["reflector"] + gap) ** 2) * 2 * size["end"]
    result["expansion"] = {
        "gap_design_mm": 1e3 * gap, "gap_grows_mm": 1e3 * wider, "graphite_free_above_mm": 1e3 * taller,
        "more_salt_beside_m3": more, "more_salt_above_m3": math.pi * size["reflector"] ** 2 * taller,
        "vessel_longer_mm": 1e3 * (size["cover"] + size["end"]) * EXPANSION * warmer}
    volume = module["masses"]["graphite"] / GRAPHITE_DENSITY
    result["graphite"] = {"weight_t": module["masses"]["graphite"] / 1e3, "lift_t": volume * salt.density((cold + limits["outlet_temperature"]) / 2) / 1e3}
    result["graphite"]["net_lift_t"] = result["graphite"]["lift_t"] - result["graphite"]["weight_t"]
    result["graphite"]["force_of_core_drop_t"] = module["drops"]["core"] * math.pi * size["core"] ** 2 / GRAVITY / 1e3

    # tubes in cross flow of the coolant, held at even spans, simply supported; the salt round it moves along
    _, coolant = streams(load_circuit(), limits)
    rho = coolant.salt.density((coolant.inlet + coolant.outlet) / 2)
    speed = coolant.mass_flow * load_circuit().loops / size["modules"] / rho / coil.free_area
    metal = math.pi / 4 * (coil.outer**2 - coil.inner**2)
    mass = metal * STEEL + math.pi / 4 * (coil.inner**2 * salt.density(cold) + 1.5 * coil.outer**2 * rho)
    bending = YOUNG * math.pi / 64 * (coil.outer**4 - coil.inner**4)
    shedding = STROUHAL * speed / coil.outer
    result["tubes"] = {"coolant_speed": speed, "shedding_Hz": shedding,
                       "longest_span_m": math.sqrt(math.pi / 2 / (1.5 * shedding) * math.sqrt(bending / mass)),
                       "fuel_pressure_stress_MPa": (module["pressure"] + module["duty"]["tube_drop"]) * coil.inner / (coil.outer - coil.inner) / 1e6}

    # hung by the flange only, weight spread evenly over the height below it
    total, length = sum(module["masses"].values()), size["cover"] + size["end"]
    middle = size["outer"] - wall / 2
    push = SIDEWAYS * GRAVITY * total
    inertia = math.pi * middle**3 * wall
    result["sideways"] = {"mass_t": total / 1e3, "force_MN": push / 1e6, "bending_stress_MPa": push * length / 2 / (math.pi * middle**2 * wall) / 1e6,
                          "with_weight_and_pressure_MPa": (push * length / 2 / (math.pi * middle**2 * wall) + module["checks"]["wall_stress"][0]) / 1e6,
                          "frequency_Hz": 3.516 / 2 / math.pi * math.sqrt(YOUNG * inertia / (total / length) / length**4), "allowable_MPa": allowed / 1e6}
    # helium in the inner skin: boron-10 burns out, so the rate of the start is not kept
    seen, life = far["outside"], 30 * limits["capacity_factor"] * YEAR
    steel = load_spec()["inor8"]
    share = steel["trace_weight_percent"]["B"] / 100 / 10.81 * MEAN_MASS * 0.199e6  # atoms of B-10 per million
    linear = seen["vessel_helium_appm_30_years_without_nickel_59"]
    result["neutrons"] = {"vessel_fast_fluence": seen["vessel_fast_fluence_30_years"], "compared_with": 1e21,
                          "vessel_thermal_fluence": seen["vessel_thermal_flux"] * life, "boron_10_appm": share,
                          "helium_appm_after_30_years": share * (1 - math.exp(-linear / share)), "helium_appm_after_3_years": share * (1 - math.exp(-linear / share / 10))}
    # tritium goes with lithium-6 times flux; its other sources are kept in the same proportion
    steps = tomllib.loads(BURNUP.read_text(encoding="utf-8"))["step"]
    first = steps[0]["li6"] * steps[0]["flux"]
    steps[-1].setdefault("flux", steps[-2]["flux"])  # the last row has none
    by_year = {s["year"]: seen["tritium_Ci_a_day"] * s["li6"] * s["flux"] / first for s in steps}
    result["tritium"] = {f"Ci_a_day_year_{y:g}": by_year[y] for y in (0, 1, 5.5, 10, 30)}

    lines = ["# Written by gaps.py. Hand estimates; properties of the metal and graphite are rounded and not sourced."]
    for part, row in result.items():
        lines += [f"[{part}]", *(f"{k} = {v:.4g}" for k, v in row.items())]
    (HERE / "gaps.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
