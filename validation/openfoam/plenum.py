"""CFD of the lower plenum of MINOR-SMR (step 10h). Writes plenum.toml next to this file.

Needs Docker and the OpenCFD image (README.md):

    PYTHONPATH=. python validation/openfoam/plenum.py
"""

from pathlib import Path

from minor.adapters.openfoam_plenum import ITERATIONS, Plenum, solve
from minor.data.salt import load_salt
from minor.design.circuit import fuel_flow
from minor.design.reference import load_design
from minor.design.smr import load_limits

OUTPUT = Path(__file__).parent / "plenum.toml"
CELL = 0.01  # m; the finer mesh has half of it
HEIGHT = 0.2  # m, of one plenum; plenum_salt_depth is the salt of both, half of each full
CORE_DROP = 2282.3  # Pa over the channels, studies/minor_smr_circuit/results.toml
# m, all assumed but the core radius (the plenum height follows minor_smr.toml)
SHAPE = {"barrel": 0.01, "gap": 0.05, "downcomer": 0.5, "channels": 0.02}
CHANGES = {"gap_0.03": {"gap": 0.03}, "gap_0.10": {"gap": 0.10},
           "height_0.10": {"height": 0.10}, "height_0.40": {"height": 0.40}}


def main():
    limits, design = load_limits(), load_design()
    salt = load_salt("msre_fuel")
    mean = (limits["inlet_temperature"] + limits["outlet_temperature"]) / 2
    density, viscosity = salt.density(mean), salt.viscosity(mean)
    flow = fuel_flow(limits) / density
    base = SHAPE | {"core_radius": design["core"]["diameter"] / 200,
                    "height": HEIGHT}
    # "finest" was added after the pressure drop missed its target, to see where it goes
    cases = {"base": ({}, CELL), "fine": ({}, CELL / 2), "finest": ({}, CELL / 4)}
    cases |= {name: (change, CELL) for name, change in CHANGES.items()}
    lines = [
        "# Written by plenum.py. Axisymmetric lower plenum; SI units; the shape is an assumption.",
        "# largest_deviation: of the flow into a ring of channels from the mean, over the mean.",
        f"volume_flow = {flow:.4f}\ndensity = {density:.1f}\nviscosity = {viscosity:.5f}",
        f"core_drop = {CORE_DROP}",
        *(f"{n} = {v:g}" for n, v in base.items()),
    ]
    found = {}
    for name, (change, cell) in cases.items():
        r = found[name] = solve(Plenum(**base | change), flow, density, viscosity, CORE_DROP, cell,
                                iterations=10000 if name == "finest" else ITERATIONS)
        print(f"{name}: deviation {r['largest_deviation']:.3f}, drop {r['plenum_pressure_drop']:.0f} "
              f"Pa, residual {r['largest_residual']:.1e}, {r['cells']} cells", flush=True)
        lines += [
            f"\n[\"{name}\"]",
            f"cell = {cell}\ncells = {r['cells']}",
            f"converged = {str(r['converged']).lower()}",
            f"largest_residual = {r['largest_residual']:.1e}",
            f"largest_deviation = {r['largest_deviation']:.4f}",
            f"plenum_pressure_drop = {r['plenum_pressure_drop']:.0f}",
            f"mass_imbalance = {r['mass_imbalance']:.1e}",
            f"y_plus_average = {r['y_plus_average']:.0f}\ny_plus_largest = {r['y_plus_largest']:.0f}",
        ]
    ring = found["fine"]
    every = max(1, len(ring["radius"]) // 20)
    base_drop, fine_drop = (found[n]["plenum_pressure_drop"] for n in ("base", "fine"))
    lines += [
        "\n[halving_the_mesh]",
        "deviation_points = "
        f"{(found['fine']['largest_deviation'] - found['base']['largest_deviation']) * 100:.2f}",
        f"pressure_drop_percent = {(fine_drop / base_drop - 1) * 100:.2f}",
        "finest_pressure_drop_percent = "
        f"{(found['finest']['plenum_pressure_drop'] / fine_drop - 1) * 100:.2f}",
        "finest_deviation_points = "
        f"{(found['finest']['largest_deviation'] - ring['largest_deviation']) * 100:.2f}",
        "\n[profile]  # of the fine mesh",
        f"radius = [{', '.join(f'{v:.3f}' for v in ring['radius'][::every])}]",
        f"relative_inflow = [{', '.join(f'{v:.4f}' for v in ring['relative_inflow'][::every])}]",
    ]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
