"""Run the MSRE natural circulation test with the L1 loop model.

    uv run python validation/msre_convection/run.py

Only the inlet temperature follows the measurement. Power, outlet temperature and flow are
results. Writes results.toml.
"""

import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from minor.core.config import load_config
from minor.core.registry import build_modules
from minor.species.decay_heat import ConstantAfterheat
from minor.species.xenon import TwoRegionXenon
from minor.transient import Simulation

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
DATA = ROOT / "minor/data/benchmarks/msre_convection.toml"
CASE = ROOT / "cases/msre_convection.toml"


def run(
    dt: float = 10.0, max_substep: float = 0.5, afterheat: float = 0.0,
    duration: float | None = None, xenon_history: float | None = None,
    graphite_offset: float = 0.0, xenon_rest: float = 0.0,
) -> dict:
    if xenon_rest and xenon_history is None:
        raise ValueError("a rest needs a xenon history")
    data = tomllib.loads(DATA.read_text())
    times, inlet = np.array(data["time"]), np.array(data["inlet_temperature"])
    if duration is not None:
        times, inlet = times[times <= duration], inlet[times <= duration]
    modules = build_modules(load_config(CASE))
    if afterheat:  # in the start state too, so the run begins steady
        modules["decay_heat"] = ConstantAfterheat("msre_u233", afterheat)
    if xenon_history is not None:
        modules["xenon"] = TwoRegionXenon(
            "msre_u233", history_power=xenon_history, history_rest=xenon_rest
        )
    simulation = Simulation(CASE, modules)
    # after the start state: the rods do not know of it
    thermal = simulation.states["thermal"]
    thermal["graphite"] = thermal["graphite"] + graphite_offset
    for module in simulation.modules.values():
        module.max_substep = max_substep

    def now():
        salt = simulation.fields["fuel_temperature"].values
        exchanger = simulation.modules["thermal"].parts["heat_exchanger"]
        return (
            simulation.fields["power"].values[0],
            salt[exchanger.start - 1],  # arriving at the exchanger: the reactor outlet
            simulation.fields["mass_flow_rate"].values[0],
        )

    rows = [now()]
    for start, end in zip(times[:-1], times[1:], strict=True):
        steps = round((end - start) / dt)
        for step in range(1, steps + 1):
            time = start + step * (end - start) / steps
            simulation.step(
                (end - start) / steps,
                inlet_temperature=float(np.interp(time, times, inlet)),
                pump_fraction=0.0,
            )
        rows.append(now())
    power, outlet, flow = np.array(rows).T
    return {"time": times, "power": power, "outlet_temperature": outlet, "mass_flow": flow}


# one cause at a time, then together; the values are assumptions for a sensitivity, not a fit
CAUSES = {
    "afterheat_31kW": {"afterheat": 31e3},  # paper 2, section 4.1.3
    "afterheat_56kW": {"afterheat": 56e3},
    "xenon_0.1MW": {"xenon_history": 1e5},
    "xenon_5MW": {"xenon_history": 5e6},  # run 17, ORNL-4396: 5 to 8 MW before the test
    "xenon_8MW": {"xenon_history": 8e6},
    # hours at zero power between 5 MW operation and the test: not reported
    **{f"xenon_5MW_rest_{h}h": {"xenon_history": 5e6, "xenon_rest": 3600.0 * h}
       for h in (6, 12, 24, 36, 48, 72)},
    "graphite_minus_5K": {"graphite_offset": -5.0},
    "graphite_minus_16K": {"graphite_offset": -16.0},
    "graphite_plus_16K": {"graphite_offset": 16.0},
    "afterheat_31kW_xenon_5MW": {"afterheat": 31e3, "xenon_history": 5e6},
}


def summary(name: str, kwargs: dict, result: dict, data: dict) -> str:
    times, measured = np.array(data["time"]), np.array(data["power"])
    later = times >= 7200  # the part where the loop has followed the cooling
    fission = result["power"]
    total = fission + kwargs.get("afterheat", 0.0)
    outlet = result["outlet_temperature"]
    mean_in_out = 0.5 * (outlet + np.array(data["inlet_temperature"]))
    return "\n".join([
        f"\n[causes.\"{name}\"]  # power in kW, temperatures in K",
        f"peak_fission = {fission.max() / 1e3:.1f}",
        f"peak_total = {total.max() / 1e3:.1f}",
        f"mean_error_fission = {np.mean(np.abs(fission - measured)) / 1e3:.1f}",
        f"mean_error_after_2h = {np.mean(np.abs(fission - measured)[later]) / 1e3:.1f}",
        f"first_outlet = {outlet[0]:.2f}",
        f"mean_outlet_error = {np.mean(np.abs(outlet - data['outlet_temperature'])):.2f}",
        f"mean_temperature_fall = {mean_in_out[0] - mean_in_out[np.argmax(fission)]:.2f}",
    ])


def attempt(name: str, kwargs: dict, job, data: dict) -> str:
    """The summary of one cause, or why the model could not run it."""
    try:
        result = job.result()
    except ValueError as error:
        return f'\n[causes."{name}"]\nfailed = "{error}"'
    return summary(name, kwargs, result, data)


def main():
    data = tomllib.loads(DATA.read_text())
    with ProcessPoolExecutor() as pool:
        first = pool.submit(run)
        second = pool.submit(run, dt=5.0, max_substep=0.25)  # the coupling step and both substeps
        result, finer = first.result(), second.result()
        others = {name: pool.submit(run, **kwargs) for name, kwargs in CAUSES.items()}
        causes = [summary("none", {}, result, data)] + [
            attempt(name, CAUSES[name], job, data) for name, job in others.items()
        ]
    difference = (result["power"] - np.array(data["power"])) / 1e3
    outlet = result["outlet_temperature"] - np.array(data["outlet_temperature"])

    def row(values, fmt="{:.1f}"):
        return "[" + ", ".join(fmt.format(v) for v in values) + "]"

    text = "\n".join(
        [
            "# Written by run.py. Values at the measured times (every 10 min).",
            f"mean_power_error_kW = {np.mean(np.abs(difference)):.1f}",
            f"mean_outlet_error_K = {np.mean(np.abs(outlet)):.2f}",
            f"peak_power_kW = {result['power'].max() / 1e3:.1f}",
            f"final_power_kW = {result['power'][-1] / 1e3:.1f}",
            f"largest_power_change_with_half_time_step_kW = "
            f"{np.max(np.abs(finer['power'] - result['power'])) / 1e3:.2f}",
            f"power_kW = {row(result['power'] / 1e3)}",
            f"outlet_temperature_K = {row(result['outlet_temperature'], '{:.2f}')}",
            f"mass_flow_kg_s = {row(result['mass_flow'], '{:.2f}')}",
            *causes,
        ]
    )
    (HERE / "results.toml").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
