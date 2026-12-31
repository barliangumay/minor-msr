"""The gap at the vessel when hot, the way of the salt down, and what holds the graphite. Writes internals.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/internals.py

Seconds. Targets H1 to H5 of docs/design/design-review.md. Starts from the layout with six return pipes; the
gap as downcomer was adopted afterwards.
"""

import itertools
import math
from pathlib import Path

from minor.data.salt import load_salt
from minor.design.circuit import GRAVITY
from minor.design.integral import load_choices, load_operation, work_out
from minor.design.internals import Annulus, hold_down, plate_thickness, shell_load, widening
from minor.design.plant import GRAPHITE_DENSITY

HERE = Path(__file__).parent
MODULUS = 172e9  # Pa, Hastelloy N at 978 K, 25e6 psi, ORNL-4541 table S.1
HEADS = 1.5  # velocity heads at inlet and outlet of the ring, assumed
STUB = 1.6  # m of pipe from a module out to the ring, assumed
PLATE, SKIRT, SKIRT_WALL, SPAN = 0.05, 2.70, 0.02, 0.55  # m: plate, skirt from plate to flange, widest panel between supports, assumed


def main():
    limits, choices, salt = load_operation(), load_choices(), load_salt("msre_fuel")
    choices["vessel"] |= {"standoff": 0.00635, "downcomer": 0}
    module = work_out(choices)
    size, volumes, cold = module["size"], module["volumes"], limits["inlet_temperature"]
    rho, flow, height = salt.density(cold), module["flow"], 2 * size["end"]
    others = module["outside"] - volumes["returns"] - volumes["standoff"]
    returns = module["drops"]["return"]
    lines = ["# Written by internals.py. m, m3, Pa, N, MPa where named."]
    laws = {"used": {}, "graphite_table_3_4": {"table_3_4": True}, "metal_as_mean": {"mean": True}}
    for (law, which), start in itertools.product(laws.items(), (0.002, 0.004, 0.00635)):
        wider = widening(size["reflector"], cold, **which)
        ring = Annulus(size["reflector"], start + wider, height)
        speed = flow / rho / ring.area
        stubs = size["modules"] * math.pi / 4 * size["return_pipe"] ** 2 * STUB
        # pipes: the ring is there as well and holds salt that hardly moves
        pipes, down = others + volumes["returns"] + ring.volume, others + stubs + ring.volume
        drop = ring.drop(salt, flow, cold, HEADS) + returns * STUB / (size["coil_low"] + size["core"] + 0.6)
        head = module["pump_head"] + (drop - returns) / salt.density(limits["outlet_temperature"]) / GRAVITY
        lines += ["[[gap]]", f'expansion = "{law}"', *(f"{k} = {v:.5g}" for k, v in {
            "cold": start, "hot": ring.gap, "ring_volume": ring.volume, "outside_with_pipes": pipes, "outside_with_ring": down,
            "ring_speed": speed, "ring_drop": drop, "pipes_drop": returns, "pump_head_with_ring": head}.items())]
        lines += [f"{k} = {str(v).lower()}" for k, v in {"H1_pipes": pipes <= 1.05 * module["outside"], "H1_ring": down <= 1.05 * module["outside"],
                  "H2": start >= 0.002, "H3": speed <= limits["salt_velocity_limit"], "H4": head <= module["pump_head"]}.items()]
    # the lower head is not in the salt volume, so it has to be filled
    dish = 2 / 3 * math.pi * size["inner"] ** 2 * size["head"]
    graphite = module["masses"]["graphite"] + GRAPHITE_DENSITY * dish
    area = math.pi * size["inner"] ** 2
    forces = hold_down(graphite, GRAPHITE_DENSITY, rho, size["surface"] - size["end"], area, module["drops"]["core"] + module["drops"]["riser"])
    allowed, length = choices["vessel"]["allowable_stress"], size["cover"] - size["end"]
    shell = shell_load(forces["together"], SKIRT, SKIRT_WALL, length, MODULUS)
    needed = plate_thickness(forces["together"] / area, SPAN, allowed)
    lines += ["[hold_down]", *(f"{k} = {v:.5g}" for k, v in {
        "lower_head_volume": dish, "graphite_t_with_lower_head": graphite / 1e3, "lift_t": forces["lift"] / GRAVITY / 1e3,
        "drag_t": forces["drag"] / GRAVITY / 1e3, "column_t": forces["column"] / GRAVITY / 1e3, "together_t": forces["together"] / GRAVITY / 1e3,
        "graphite_t_on_its_support_when_drained": graphite / 1e3, "plate": PLATE, "plate_needed": needed,
        "plate_needed_without_inner_supports": plate_thickness(forces["together"] / area, size["inner"], allowed),
        "skirt_stress_MPa": shell["stress"] / 1e6, "skirt_buckling_MPa": shell["buckling"] / 1e6,
        "steel_t": 8860 * (area * PLATE + 2 * math.pi * SKIRT * SKIRT_WALL * length) / 1e3,
        "free_height": widening(2 * size["end"], cold)}.items()),
        f"H5 = {str(needed <= PLATE and shell['stress'] <= min(allowed, shell['buckling'] / 2)).lower()}"]
    (HERE / "internals.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
