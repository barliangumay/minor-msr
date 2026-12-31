"""Factor on the temperature coefficients from recorded readings and a known rod position.

The ensemble filter cannot find this factor: it also has to guess the heat sink, and trades one for
the other. Here the heat sink drops out. The measured core inlet temperature drives a model of the
core alone (point kinetics, core salt, graphite), and the factor is the one whose power curve fits
the readings best over the whole record. The first power and first inlet temperature are fitted
with it. A record in which neither rods nor inlet temperature move says nothing about the factor.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from minor.twin.msre import PARAMETERS, Twin

SMOOTHING = 30.0  # s, window that takes the noise off the inlet reading; the loop takes 25 s
STEADY = 30.0  # s, the start of the record, whose mean is the first guess of the power


def core_power(factor, power, inlet, inserted, dt: float, reactor: str = "msre") -> np.ndarray:
    """Power (W) at every reading, from the steady state at `power` and `inlet[0]`.

    `inlet` (K) and `inserted` reactivity are given at every reading. Same equations as the twin.
    """
    twin = Twin(1, power, inlet[0], spread=False, reactor=reactor)
    beta, decay, generation = twin.beta, twin.decay, twin.generation
    n, out, back = len(decay), 1 / twin.core_time, 1 / twin.loop_time
    kinetics = np.zeros((1 + 2 * n, 1 + 2 * n))
    born = np.arange(1, 1 + n)
    kinetics[0, born] = decay
    kinetics[born, 0] = beta / generation
    kinetics[born, born] = -(decay + out)
    kinetics[born, born + n] = back
    kinetics[born + n, born] = out
    kinetics[born + n, born + n] = -(decay + back)

    h, flow, share = twin.conductance, 2 * twin.rate, twin.graphite_share
    stores = twin.capacity[:2] / dt
    balance = np.linalg.inv([[stores[0] + h + flow, -h], [-h, stores[1] + h]])
    start = np.array([twin.state["fuel"][0], twin.state["graphite"][0]])
    coefficients = np.array([twin.fuel_coefficient, twin.graphite_coefficient])

    state = np.concatenate([[power], twin.state["core"][0], twin.state["loop"][0]])
    hot, identity, powers = start, np.eye(len(state)), [power]
    for index in range(1, len(inlet)):
        reactivity = (
            twin.critical[0] + inserted[index] - inserted[0]
            + factor * coefficients @ (hot - start)
        )
        kinetics[0, 0] = (reactivity - beta.sum()) / generation
        state = np.linalg.solve(identity - dt * kinetics, state)
        heat = state[0] * np.array([1 - share, share]) + [flow * inlet[index], 0.0]
        hot = balance @ (stores * hot + heat)
        powers.append(state[0])
    return np.array(powers)


def fit_feedback(power, inlet, inserted, power_sigma: float, dt: float,
                 reactor: str = "msre") -> tuple[float, float]:
    """The factor and its standard deviation from the noise of the power readings alone.

    What the model lacks is not in the deviation: validation/twin measures that against L1. Where
    the record says nothing, the first guess of the twin and its deviation hold the answer.
    """
    power, inlet, inserted = (np.asarray(v, dtype=float) for v in (power, inlet, inserted))
    if not power.shape == inlet.shape == inserted.shape or power.ndim != 1:
        raise ValueError("power, inlet and inserted need one value per reading each")
    window = 2 * int(SMOOTHING / dt / 2) + 1
    if window < 5 or power.size < 2 * window:
        raise ValueError(f"need steps below {SMOOTHING / 4:g} s and {2 * SMOOTHING:g} s of record")
    if not all(np.isfinite(v).all() for v in (power, inlet, inserted)):
        raise ValueError("a reading is missing: give a record without gaps")
    if not power_sigma > 0:
        raise ValueError(f"power_sigma must be > 0 W, got {power_sigma}")
    smooth = savgol_filter(inlet, window, 2)
    first = power[: int(STEADY / dt)].mean()
    guess, deviation, _ = PARAMETERS["feedback"]

    def residuals(unknowns):
        factor, scale, offset = unknowns
        start = smooth.copy()
        start[0] += offset
        model = core_power(factor, scale * first, start, inserted, dt, reactor)
        return np.append((power - model) / power_sigma, (factor - guess) / deviation)

    fit = least_squares(residuals, [guess, 1.0, 0.0], diff_step=1e-3,
                        bounds=([0.05, 0.5, -20.0], [5.0, 2.0, 20.0]))
    covariance = np.linalg.inv(fit.jac.T @ fit.jac)
    return float(fit.x[0]), float(np.sqrt(covariance[0, 0]))
