"""MINOR-SMR when pumps stop, the heat sink fails or the load falls. Writes results.toml and
curves.npz (columns: time, power, decay power, flow in core and loop b, core inlet and outlet,
hottest salt and graphite, coldest and hottest coolant, coolant to the steam generator, coldest
salt, reactivity of salt and graphite in pcm).

    PYTHONPATH=. uv run python studies/minor_smr_plant/run.py [case ...]

WORKERS processes, six if not set. The first ten cases also run with twice the cells and with half the time step.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import math  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from minor.components.pump import load_pump  # noqa: E402
from minor.coupling.plant import msre_thermal  # noqa: E402
from minor.data.salt import SaltRangeWarning  # noqa: E402
from minor.design.plant import smr_plant, smr_thermal  # noqa: E402
from minor.design.reference import load_design  # noqa: E402

HERE = Path(__file__).parent
SCRAM = -0.03  # inserted in 2 s; the rods are not designed yet
END, FINE = 900.0, 120.0  # s; short steps until FINE


def ramp(start, end, over):
    return lambda t: start + (end - start) * min(t / over, 1.0)


def scram(t):
    return SCRAM * min(max(t - 1.0, 0.0) / 2.0, 1.0)


# plant options, kinetics, disturbances as functions of time
OFF = {"pump_drive": lambda t: 0.0}
CASES = {
    "fuel_pumps": ({}, {}, OFF),
    "fuel_pumps_scram": ({}, {}, OFF | {"inserted_reactivity": scram}),
    "one_fuel_pump": ({}, {}, {"pump_drive": lambda t: [1.0, 0.0]}),
    "one_fuel_pump_check_valve": ({"check_valves": True}, {}, {"pump_drive": lambda t: [1.0, 0.0]}),
    "coolant_pumps": ({}, {}, {"coolant_drive": lambda t: 0.0}),
    "heat_sink": ({}, {}, {"sink_fraction": lambda t: 0.0}),
    "blackout": ({}, {}, OFF | {"coolant_drive": lambda t: 0.0, "sink_fraction": lambda t: 0.0,
                                "inserted_reactivity": scram}),
    "fuel_pumps_runback": ({}, {}, OFF | {"sink_fraction": ramp(1.0, 0.05, 30.0)}),
    "one_fuel_pump_runback": ({}, {}, {"pump_drive": lambda t: [1.0, 0.0],
                                       "sink_fraction": lambda t: [1.0, ramp(1.0, 0.0, 30.0)(t)]}),
    "half_load": ({}, {}, {"sink_fraction": ramp(1.0, 0.5, 60.0)}),
}
for _lift in (0.0, 2.5, 10.0):
    CASES[f"fuel_pumps_lift_{_lift:g}"] = ({"lift": _lift}, {}, OFF)
for _coast in (5.0, 30.0):
    CASES[f"fuel_pumps_coast_{_coast:g}"] = ({"coast_time": _coast}, {}, OFF)
for _delay in (20, 40, 60):
    CASES[f"fuel_pumps_runback_after_{_delay}"] = ({}, {}, OFF | {
        "sink_fraction": lambda t, delay=_delay: ramp(1.0, 0.05, 30.0)(max(t - delay, 0.0))})
# the coastdown of the pumps is not designed: 1.7 and 6.8 s halve the speed when the exponential
# coastdowns of 2 and 8 s do that studies of salt reactors assume (OSTI 1479811; Pettersen, PSI, 2016)
for _coast in (1.7, 6.8):
    for _delay in (20, 40):
        CASES[f"fuel_pumps_runback_after_{_delay}_coast_{_coast:g}".replace(".", "p")] = ({"coast_time": _coast}, {}, OFF | {
            "sink_fraction": lambda t, delay=_delay: ramp(1.0, 0.05, 30.0)(max(t - delay, 0.0))})
CASES["coolant_pumps_runback"] = ({}, {}, {"coolant_drive": lambda t: 0.0, "sink_fraction": ramp(1.0, 0.05, 30.0)})
CASES["fuel_pumps_clean"] = ({"fouling": 0.0}, {}, OFF)
CASES["fuel_pumps_weak_feedback"] = ({}, {"salt_coefficient": -1.0e-5, "graphite_coefficient": -1.0e-5}, OFF)
MAIN = 10  # these first cases are checked with finer cells and steps


def one(name: str, refine: float = 1.0, shorter: float = 1.0, freezing: bool = False) -> tuple[dict, np.ndarray]:
    warnings.simplefilter("ignore", SaltRangeWarning)  # the highest temperature says it
    options, kinetics, disturbances = CASES[name]
    thermal = smr_thermal(refine=refine, freezing=freezing, **options)
    plant = smr_plant(thermal, kinetics)
    plant.tolerance = 1e-5
    fuel, coolant = thermal.fuel.cells, thermal.coolant.cells
    design = thermal.fuel.design[0]
    index = [p.name for p in thermal.fuel.pipes].index("hot_b")

    neutronics = plant.modules["neutronics"]

    def feedback():
        """Of salt and graphite, pcm; what counts is the change from the start."""
        shape, (salt, graphite) = neutronics.weight, neutronics.coefficients
        return (1e5 * salt * shape @ plant.fields["fuel_temperature"].values[fuel["core"]],
                1e5 * graphite * shape @ plant.fields["graphite_temperature"].values)

    def row():
        f = plant.fields
        t, c = f["fuel_temperature"].values, f["coolant_temperature"].values
        return (plant.time, f["power"].values[0] / 1e6, f["decay_power"].values[0] / 1e6,
                f["mass_flow_rate"].values[0] / design, f["pipe_flow_rate"].values[index] / design * 2,
                t[fuel["core"].start], t[fuel["core"].stop - 1], t.max(),
                f["graphite_temperature"].values.max(), c.min(), c.max(),
                c[coolant["coolant_hot_a"].stop - 1], t.min(), *feedback(),
                *(f[f"{n}_solid_fraction"].values.max() for n in ("fuel", "coolant") if freezing))

    rows = [row()]
    while plant.time < END - 1e-6:
        dt = (0.5 if plant.time < FINE - 1e-6 else 2.5) * shorter
        now = plant.time + dt
        plant.step(dt, **{k: v(now) for k, v in disturbances.items()})
        rows.append(row())
    rows = np.array(rows)
    top = int(rows[:, 7].argmax())
    frozen = {}
    for name, column, salt in (("coolant", 9, thermal.coolant.salt), ("fuel", 12, thermal.fuel.salt)):
        below = rows[:, column] < salt.liquidus  # the model lets the salt flow on
        if freezing:  # the temperature stays at the liquidus: the solid share says it
            solid = rows[:, 15 if name == "fuel" else 16]
            below = solid > 0
            frozen[f"{name}_highest_solid_share"] = solid.max()
            frozen[f"{name}_half_solid_at"] = rows[(solid >= 0.5).argmax(), 0] if (solid >= 0.5).any() else math.inf
        frozen[f"{name}_freezes_at"] = rows[below.argmax(), 0] if below.any() else math.inf
    return frozen | {
        "highest_fuel": rows[top, 7], "at": rows[top, 0], "highest_core_outlet": rows[:, 6].max(),
        "highest_graphite": rows[:, 8].max(), "lowest_coolant": rows[:, 9].min(), "lowest_fuel": rows[:, 12].min(),
        "highest_coolant": rows[:, 10].max(), "highest_power": rows[:, 1].max(),
        "final_fission_power": rows[-1, 1], "final_flow": rows[-1, 3], "final_flow_loop_b": rows[-1, 4],
        "final_core_inlet": rows[-1, 5], "final_core_outlet": rows[-1, 6],
        "final_salt_reactivity": rows[-1, 13] - rows[0, 13],
        "final_graphite_reactivity": rows[-1, 14] - rows[0, 14],
    }, rows


def start() -> dict:
    """The plant before anything happens."""
    warnings.simplefilter("ignore", SaltRangeWarning)
    plant = smr_plant()
    kinetics, state = plant.modules["neutronics"], plant.states["neutronics"]
    reached = kinetics._emission(state["precursors"]) * kinetics.generation_time / state["power"][0]
    return {"core_flow": plant.fields["mass_flow_rate"].values[0], "beta": 1e5 * kinetics.fractions.sum(),
            "delayed_loss": 1e5 * (kinetics.fractions.sum() - reached),
            "decay_power": plant.fields["decay_power"].values[0] / 1e6,
            "fouling": plant.modules["thermal"].joints[0][0].fouling}


def msre_coastdown() -> dict:
    """Two numbers of the pump: rest after 10 s (ORNL-TM-728, p. 151) and half of the flow at the time
    of the benchmark. The rest of the curve is what the model makes of them."""
    import tomllib
    from importlib.resources import files

    text = (files("minor.data") / "benchmarks" / "msre_pump.toml").read_text(encoding="utf-8")
    table = tomllib.loads(text)["coastdown"]
    time, flow = np.array(table["flow_time"]), np.array(table["flow_fraction"])
    half = float(np.interp(-0.5, -flow, time))

    def curve(friction, dt=0.02):
        root = math.sqrt(friction)
        pump = load_pump("msre_fuel", friction=friction, coast_time=10 * root / math.atan(1 / root))[0]
        net = msre_thermal(pump=pump).fuel
        flat, speed = np.full(net.size, 922.0), 1.0
        loops = net.steady_flow(flat, [1.0])
        first, out = net.flows(loops)[0], [1.0]
        for _ in range(round(20 / dt)):
            speed = pump.coast(speed, dt)
            loops = net.advance_flow(loops, flat, [speed], dt)
            out.append(net.flows(loops)[0] / first)
        return np.arange(len(out)) * dt, np.array(out), pump

    def miss(friction):
        t, out, _ = curve(friction, 0.05)
        return float(np.interp(half, t, out)) - 0.5

    friction = brentq(miss, 0.02, 20, xtol=1e-3)
    t, out, pump = curve(friction)
    found = np.interp(time, t, out)
    return {"half_flow_at": half, "friction": friction, "coast_time": pump.coast_time,
            "time": time.tolist(), "benchmark": flow.tolist(), "model": found.round(4).tolist(),
            "rms_until_10_s": float(np.sqrt(np.mean((found - flow)[time <= 10] ** 2)))}


def main():
    names = sys.argv[1:] or list(CASES)
    main_cases = [n for n in list(CASES)[:MAIN] if n in names]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "6"))) as pool:
        fine = {n: (pool.submit(one, n, 2.0), pool.submit(one, n, 1.0, 0.5)) for n in main_cases}
        jobs = {n: pool.submit(one, n) for n in names}
        begin = pool.submit(start)
        coastdown = pool.submit(msre_coastdown)
        layout = load_design()["layout"]
        lines = ["# Written by run.py. K, MW, s; flows over their design values; steps of 0.5 s for two minutes, then 2.5 s.",
                 f"scram = {SCRAM}", f"exchanger_lift = {layout['exchanger_lift']}"]
        curves = {}
        for name, job in jobs.items():
            row, curves[name] = job.result()
            if name in fine:
                for what, other in zip(("cells", "steps"), fine[name], strict=True):
                    better = other.result()[0]
                    row[f"finer_{what}_highest_fuel"] = better["highest_fuel"]
                    row[f"finer_{what}_final_fission_power"] = better["final_fission_power"]
            print(name, {k: round(float(v), 3) for k, v in row.items()}, flush=True)
            lines += [f"\n[case.{name}]", *(f"{k} = {v:.6g}" for k, v in row.items())]
        lines += ["\n[start]  # pcm, kg/s, MW, m^2 K/W", *(f"{k} = {v:.6g}" for k, v in begin.result().items())]
        lines.append("\n[msre_coastdown]")
        for k, v in coastdown.result().items():
            lines.append(f"{k} = {v if isinstance(v, list) else format(v, '.4g')}")
    (HERE / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savez_compressed(HERE / "curves.npz", **curves)


if __name__ == "__main__":
    main()
