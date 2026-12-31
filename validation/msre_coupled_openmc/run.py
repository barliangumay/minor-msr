"""MSRE at 10 MW: OpenMC coupled with channel heating. Writes results.toml.

The graphite region has 4 axial layers and 2 rings with their own salt and graphite
temperature. OpenMC gives the power in each zone, a heat balance along each ring gives the
temperatures, and OpenMC is run again. Needs OpenMC and OPENMC_CROSS_SECTIONS:

    PYTHONPATH=. python validation/msre_coupled_openmc/run.py
"""

import tempfile
import tomllib
from pathlib import Path

import numpy as np
import openmc

from minor.adapters.openmc_msre import build_model, load_spec

HERE = Path(__file__).parent
PARTICLES, BATCHES, INACTIVE = 40000, 150, 50
LAYERS = 4
POWER = 1e7  # W
INLET = 908.15  # K
HEAT_CAPACITY = 1967.8  # J/(kg K), TM-728
MASS_FLOW = 169.747  # kg/s
GRAPHITE_SHARE = 0.07  # of the fission heat, TM-730
CONDUCTANCE = 36000.0  # W/K, graphite to salt
ITERATIONS = 4


def run(spec, zones, outlet, seed):
    model = build_model(
        spec, fuel_temperature=INLET, graphite_temperature=INLET, particles=PARTICLES,
        batches=BATCHES, inactive=INACTIVE, seed=seed, zones=zones,
    )
    radius, top = spec["graphite_radius"], spec["graphite_top"]
    mesh = openmc.CylindricalMesh(
        r_grid=[0.0, radius / 2, radius], z_grid=np.linspace(0, top, LAYERS + 1)
    )
    inside = openmc.Tally(name="zones")
    inside.filters, inside.scores = [openmc.MeshFilter(mesh)], ["kappa-fission"]
    total = openmc.Tally(name="total")
    total.scores = ["kappa-fission"]
    model.tallies = openmc.Tallies([inside, total])
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
        model.run(cwd=folder, output=False)
    ) as result:
        power = result.get_tally(name="zones").mean.reshape(LAYERS, 2)  # radius fastest
        whole = result.get_tally(name="total").mean.ravel()[0]
        return result.keff.nominal_value, result.keff.std_dev, POWER * power / whole


def temperatures(spec, heat):
    """Zone temperatures from the zone power (W), (layers, 2)."""
    ring_area = np.array([1.0, 3.0]) / 4  # of the two rings of equal radial width
    flow = MASS_FLOW * ring_area
    rest = POWER - heat.sum()  # plenums and annulus: warms the salt before the core
    warm = INLET + rest / (HEAT_CAPACITY * MASS_FLOW)
    fuel = warm + (np.cumsum(heat, axis=0) - heat / 2) / (HEAT_CAPACITY * flow)
    # conductance per zone in proportion to its graphite volume
    conductance = CONDUCTANCE * ring_area / LAYERS
    graphite = fuel + GRAPHITE_SHARE * heat / conductance
    return fuel, graphite, warm + heat.sum() / (HEAT_CAPACITY * MASS_FLOW)


def main():
    spec = load_spec()
    edges = np.linspace(0, spec["graphite_top"], LAYERS + 1)
    zones = {"z_edges": edges, "radius": spec["graphite_radius"] / 2,
             "fuel": np.full((LAYERS, 2), INLET), "graphite": np.full((LAYERS, 2), INLET)}
    cold, cold_std, heat = run(spec, zones, INLET, seed=1)
    print(f"zero power: k {cold:.5f} +- {cold_std:.5f}", flush=True)
    ks = []
    for iteration in range(1, ITERATIONS + 1):
        zones["fuel"], zones["graphite"], outlet = temperatures(spec, heat)
        k, std, new = run(spec, zones, outlet, seed=1 + iteration)
        change = np.abs(new - heat).max() / heat.max()
        heat = new
        ks.append((k, std))
        print(f"iteration {iteration}: k {k:.5f} +- {std:.5f}, power change {change:.3f}",
              flush=True)
    fuel, graphite, outlet = temperatures(spec, heat)
    k, std = np.mean([k for k, _ in ks[1:]]), np.mean([s for _, s in ks[1:]]) / 3**0.5
    defect = (1 / k - 1 / cold) * 1e5
    error = np.hypot(std, cold_std) / k**2 * 1e5
    diffusion = tomllib.loads(
        (HERE.parent / "msre_diffusion" / "results_coupled.toml").read_text(encoding="utf-8")
    )
    lines = [
        "# Written by run.py. Reactivity in pcm, temperatures in K. [value, one sigma].",
        f'openmc_version = "{openmc.__version__}"',
        f"keff_zero_power = [{cold:.5f}, {cold_std:.5f}]",
        f"keff_10MW = [{k:.5f}, {std:.5f}]",
        f"power_defect = [{defect:.0f}, {error:.0f}]",
        f"power_defect_diffusion = {diffusion['power_defect_10MW']}",
        f"outlet_temperature = {outlet:.2f}",
        f"max_zone_salt_temperature = {fuel.max():.2f}",
        f"max_zone_graphite_temperature = {graphite.max():.2f}",
        "zone_power_W = [" + ", ".join(f"[{a:.4g}, {b:.4g}]" for a, b in heat) + "]"
        "  # layers bottom up, [inner, outer] ring",
    ]
    (HERE / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
