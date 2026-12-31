"""CNRS step 2.1 with point kinetics and one temperature, against the spatial solution.

Linearised: with D the feedback reactivity held at 1 GW (step 1.2), tau = heat capacity / gamma
and G(s) = 1 / (Lambda s + sum beta_i s / (s + lambda_i)), the relative power per relative
change of gamma is D G / (1 + tau s + D G). No shape change and no precursor drift.
"""

import tomllib
from pathlib import Path

import numpy as np

from minor.core.grid import Grid
from minor.coupling.cavity import HEAT_TRANSFER, solve_coupled
from minor.data.cnrs import load_cnrs

HERE = Path(__file__).parent


def response(frequency, data, generation_time: float, feedback: float):
    """(gain, phase in degrees) of the point model; `feedback` is D, positive."""
    s = 2j * np.pi * np.asarray(frequency, dtype=float)[..., None]
    g = 1 / (generation_time * s[..., 0] + (data.beta * s / (s + data.decay)).sum(axis=-1))
    tau = data.heat_capacity / HEAT_TRANSFER
    # heating of the sink lowers the temperature, which raises the power
    ratio = feedback * g / (1 + tau * s[..., 0] + feedback * g)
    return np.abs(ratio), np.degrees(np.angle(ratio))


def main():
    data = load_cnrs()
    grid = Grid(20, 20, data.length, data.length)
    static = solve_coupled(
        grid, data, 1e9, 0.0, moving_precursors=False, feedback=False, buoyancy=False
    )
    lifetime = (data.inverse_velocity[:, None, None] * static.flux).sum()
    lifetime /= (np.tensordot(data.nu * data.fission, static.flux, axes=1)).sum()
    coupled = tomllib.loads((HERE / "results_coupled.toml").read_text(encoding="utf-8"))
    spatial = tomllib.loads((HERE / "results_transient.toml").read_text(encoding="utf-8"))
    feedback = -coupled["rho_1.2"] * 1e-5
    gain, phase = response(spatial["frequency_Hz"], data, lifetime, feedback)
    lines = [
        "# Written by point_kinetics.py. Point model against the spatial solution of step 2.1.",
        f"generation_time_s = {lifetime:.4g}",
        f"feedback_reactivity = {feedback:.6g}",
        f"frequency_Hz = {spatial['frequency_Hz']}",
        f"gain = [{', '.join(f'{v:.4f}' for v in gain)}]",
        f"phase_shift = [{', '.join(f'{v:.2f}' for v in phase)}]",
        f"gain_minus_spatial = [{', '.join(f'{v:+.4f}' for v in gain - spatial['gain'])}]",
        "phase_minus_spatial = "
        f"[{', '.join(f'{v:+.2f}' for v in phase - spatial['phase_shift'])}]",
    ]
    (HERE / "results_point.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
