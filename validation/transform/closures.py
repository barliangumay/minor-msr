"""Why TRANSFORM and L1 differ on MINOR-SMR and on the MSRE with both loops: laws of the library put
into L1, one at a time. Two further runs change the friction of L1 itself, to see how much the pump
stop depends on it: Colebrook's law in the pipes, and the viscosity held at its design value.

    PYTHONPATH=. uv run python validation/transform/closures.py

Writes results_closures.toml. About a minute.
"""

import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

from minor.components.network import Network  # noqa: E402
from minor.coupling.plant import first_guess, msre_with_coolant  # noqa: E402
from minor.data.salt import SaltRangeWarning  # noqa: E402
from minor.design.exchanger import LEAKAGE_HEAT  # noqa: E402
from minor.design.plant import smr_plant, smr_thermal  # noqa: E402
from minor.thermal import plant_1d  # noqa: E402
from minor.thermal.friction import tube_bank  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "studies/minor_smr_plant"))
CASES = {"none": (), "tubes": ("tubes",), "shell": ("shell",), "both": ("tubes", "shell"),
         "colebrook": ("colebrook",), "design_viscosity": ("design_viscosity",)}


def colebrook(reynolds):
    """Darcy factor of a smooth pipe, not below 64 / Re; 64 / Re alone under Re = 700."""
    x = 5.0
    for _ in range(30 if reynolds >= 700 else 0):
        x = -2 * math.log10(2.51 * x / reynolds)
    return max(64 / reynolds, x**-2) if reynolds >= 700 else 64 / reynolds


def colebrook_factors(network, reynolds):
    out = np.ones(len(reynolds))
    for i, law in enumerate(network.loss_law):
        if law == "pipe":
            out[i] = colebrook(reynolds[i])
        elif law == "tube_bank":
            out[i] = tube_bank(reynolds[i], network.loss_pitch[i])
    return out


def hold_viscosity():
    losses = Network.losses

    def held(self, flows, temperatures, openings=None):
        salt, design = self.salt, self.viscosity
        self.salt = SimpleNamespace(viscosity=lambda t: design * np.ones_like(t))
        try:
            return losses(self, flows, temperatures, openings)
        finally:
            self.salt = salt

    Network.losses = held


def dittus_boelter(reynolds, prandtl):
    """In the tubes, with the library's passage to laminar flow between 2300 and 4000."""
    share = (1 + np.tanh(np.tan(np.pi / 2 * np.clip((reynolds - 3150) / 850, -0.999999, 0.999999)))) / 2
    return share * 0.023 * reynolds**0.8 * prandtl**0.4 + (1 - share) * 4.36


def grimison(hx, salt, t, flow):
    """Across the bank: ten rows and more, triangular, with the constants of the library's table for
    a pitch of 1.25 to 1.5 diameters; the speed is that between the tubes."""
    mu, cp, k = salt.viscosity(t), salt.heat_capacity(t), salt.conductivity(t)
    across, along = hx.pitch / hx.outer, np.sqrt(3) / 2 * hx.pitch / hx.outer
    rows, columns = [0.60, 0.90, 1.00, 1.125, 1.25, 1.50], [1.25, 1.50]
    factors = [[0.518, 0.497], [0.518, 0.497], [0.518, 0.497], [0.518, 0.501], [0.518, 0.505], [0.451, 0.460]]
    powers = [[0.556, 0.558], [0.556, 0.558], [0.556, 0.558], [0.556, 0.556], [0.556, 0.554], [0.568, 0.562]]
    c, m = (np.interp(across, columns, [np.interp(along, rows, np.array(x)[:, i]) for i in (0, 1)])
            for x in (factors, powers))
    reynolds = np.maximum(flow, 1e-3) / hx.cross_area * hx.outer / mu
    return LEAKAGE_HEAT * 1.13 * c * reynolds**m * (mu * cp / k) ** (1 / 3) * k / hx.outer


def one(names) -> dict:
    warnings.simplefilter("ignore", SaltRangeWarning)
    if "tubes" in names:
        plant_1d._nusselt = dittus_boelter
    if "shell" in names:
        plant_1d._outside = grimison
    if "colebrook" in names:
        Network._factors = colebrook_factors
    if "design_viscosity" in names:
        hold_viscosity()
    import run as study

    thermal = smr_thermal()
    plant = smr_plant(thermal)
    fuel, core = plant.fields["fuel_temperature"].values, thermal.core_cells
    found, rows = study.one("fuel_pumps")
    back = rows[(rows[:, 0] > 300) & (rows[:, 1] > 40), 0]
    msre = msre_with_coolant(cells=100)
    x = msre.solve_steady({"power": first_guess(msre, 10e6)["power"]})[0]["temperature"]
    return {"core_inlet": fuel[core.start], "core_outlet": fuel[core.stop - 1],
            "flow": plant.fields["mass_flow_rate"].values[0],
            "flow_300_s": np.interp(300, rows[:, 0], rows[:, 3]) / rows[0, 3], "back_at_40_mw": back[0],
            "highest_fuel": found["highest_fuel"], "at": found["at"], "final_power": found["final_fission_power"],
            "msre_core_inlet": x[msre.core_cells.start], "msre_core_outlet": x[msre.core_cells.stop - 1],
            "msre_hottest_coolant": x[msre.at_coolant].max()}


def main():
    # a fresh process for each, as the laws are swapped in place
    with ProcessPoolExecutor(4, max_tasks_per_child=1) as pool:
        rows = dict(zip(CASES, pool.map(one, CASES.values()), strict=True))
    lines = ["# Written by closures.py: L1 with heat transfer laws of TRANSFORM. K, kg/s, s, MW; flow_300_s over design."]
    for name, row in rows.items():
        print(name, {k: round(float(v), 2) for k, v in row.items()})
        lines += [f"\n[{name}]", *(f"{k} = {v:.6g}" for k, v in row.items())]
    (HERE / "results_closures.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
