"""Coupled MSRE steady state: circulation loss and temperatures. Writes results_coupled.toml.

    uv run python validation/msre_diffusion/run_coupled.py
"""

import tomllib
from importlib.resources import files
from pathlib import Path

import numpy as np

from minor.coupling.msre import solve_msre_coupled

HERE = Path(__file__).parent


def main():
    zero = solve_msre_coupled(power=0.0)
    static = solve_msre_coupled(power=0.0, moving_precursors=False)
    full = solve_msre_coupled(power=1e7)
    pump = tomllib.loads((files("minor.data") / "benchmarks" / "msre_pump.toml").read_text())
    measured = np.mean(pump["startup"]["reactivity"][-20:]) * 1e5
    sigma = np.mean(pump["startup"]["sigma"][-20:]) * 1e5
    lines = [
        "# Written by run_coupled.py. Reactivity in pcm, temperatures in K, flow in m^3/s.",
        f"circulation_loss = {(1 / zero.k - 1 / static.k) * 1e5:.1f}",
        f"circulation_loss_measured = [{measured:.1f}, {sigma:.1f}]  # value, sigma",
        f"power_defect_10MW = {(1 / full.k - 1 / zero.k) * 1e5:.1f}",
        f"core_flow = {full.core_flow:.5f}",
        f"bypass_flow = {full.bypass_flow:.5f}",
        f"outlet_temperature = {full.outlet_temperature:.2f}",
        f"max_salt_temperature = {full.salt_temperature.max():.2f}",
        f"max_graphite_temperature = {full.graphite_temperature.max():.2f}",
        f"peak_power_density_W_m3 = {full.power.max():.4g}",
    ]
    (HERE / "results_coupled.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
