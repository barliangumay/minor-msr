"""Coolant salt candidates on the same duty (design phase D0).

The numbers compare salts with each other. They do not size the heat exchanger.
"""

import numpy as np

from minor.data.salt import load_salt


def compare(
    salt_name: str,
    heat: float,
    t_cold: float,
    t_hot: float,
    fuel_inlet: float,
    fuel_outlet: float,
) -> dict[str, float]:
    """Coolant that takes `heat` [W] from t_cold to t_hot [K] in counterflow with the fuel.

    `fuel_inlet` and `fuel_outlet` are those of the core. `heat_transfer_index` is the part of
    the Dittus-Boelter coefficient that depends on the salt, at one velocity and diameter.
    `pumping_index` is the same for the pumping power in one geometry, at the flow that the
    duty needs.
    """
    if not (t_cold < t_hot and t_cold < fuel_inlet and t_hot < fuel_outlet):
        raise ValueError(
            f"coolant {t_cold}-{t_hot} K must warm up and stay below the fuel "
            f"{fuel_inlet}-{fuel_outlet} K"
        )
    salt = load_salt(salt_name)
    mean = 0.5 * (t_cold + t_hot)
    rho, cp = salt.density(mean), salt.heat_capacity(mean)
    mu, k = salt.viscosity(mean), salt.conductivity(mean)
    mass_flow = heat / (cp * (t_hot - t_cold))
    volume_flow = mass_flow / rho
    hot_end, cold_end = fuel_outlet - t_hot, fuel_inlet - t_cold
    lmtd = hot_end if np.isclose(hot_end, cold_end) else (cold_end - hot_end) / np.log(
        cold_end / hot_end
    )
    return {
        "mass_flow": mass_flow,
        "volume_flow": volume_flow,
        "lmtd": float(lmtd),
        "freeze_margin": t_cold - salt.liquidus,
        "heat_transfer_index": rho**0.8 * cp**0.4 * k**0.6 / mu**0.4,
        "pumping_index": mu**0.25 * rho**0.75 * volume_flow**2.75,
    }
