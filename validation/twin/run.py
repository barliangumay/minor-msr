"""The L0 twin on synthetic L1 data and on the MSRE convection test. Writes results.toml.

    PYTHONPATH=. uv run python validation/twin/run.py

Synthetic data come from the L1 loop model, with unknown temperature coefficients, a reactivity
step and a change of the heat sink. The process noise is scaled by one factor chosen on the
calibration cases, and the offset between L1 and L0 for every hidden quantity is measured on
them too. Coverage is reported on the test cases only.
"""

import tomllib
from concurrent.futures import ProcessPoolExecutor
from importlib.resources import files
from pathlib import Path

import numpy as np
from scipy import stats

from minor.core.config import load_config
from minor.core.registry import build_modules
from minor.transient import Simulation
from minor.twin.feedback import fit_feedback
from minor.twin.msre import NOISE, PARAMETERS, Twin

HERE = Path(__file__).parent
CASE = files("minor.data") / "cases" / "msre_loop.toml"
DURATION, DT = 600, 1.0
SIGMA = np.array([8e4, 0.5, 0.5])  # power W, inlet K, outlet K
# test cases 100 to 129, 200 to 215, 400 to 429 and 500 to 529 were looked at while the twin was
# changed
CALIBRATION, TEST = range(0, 16), range(600, 630)
WORTH_ERROR = 0.03  # relative standard deviation of the rod worth, for the fit of the feedback
SCALES = (0.5, 1.0, 2.0, 4.0)
MEMBERS = 200
HIDDEN = ("graphite", "fuel", "reactivity", "sink", "feedback")
FIRST, EVERY = 30, 10  # s, the times at which coverage is counted
FAILS_AT = 300  # s, the outlet sensor


def plant(feedback: float) -> Simulation:
    """L1 with both temperature coefficients times `feedback`, at its own steady state."""
    modules = build_modules(load_config(CASE))
    modules["neutronics"].fuel_coefficient *= feedback
    modules["neutronics"].graphite_coefficient *= feedback
    return Simulation(CASE, modules)  # after the scaling: the start is critical with it


def truth(seed: int) -> dict:
    """One L1 transient: what the sensors read and what is hidden."""
    generator = np.random.default_rng(seed)
    feedback = generator.uniform(0.8, 1.2)
    step_at, step = generator.uniform(60, 200), generator.uniform(-2e-4, 3e-4)
    sink_at, sink = generator.uniform(250, 400), generator.uniform(0.7, 1.0)
    simulation = plant(feedback)
    core = simulation.modules["thermal"].core
    rows = []
    for index in range(1, DURATION + 1):
        time = index * DT
        inserted = step if time >= step_at else 0.0
        share = sink if time >= sink_at else 1.0
        simulation.step(DT, time=time, inserted_reactivity=inserted, sink_fraction=share)
        fields = simulation.fields
        fuel = fields["fuel_temperature"].values[core]
        rows.append((
            fields["power"].values[0], fields["inlet_temperature"].values[0], fuel[-1],
            fields["graphite_temperature"].values.mean(), fuel.mean(), inserted, share, feedback,
        ))
    table = np.array(rows)
    names = ("power", "inlet", "outlet", *HIDDEN)
    data = dict(zip(names, table.T, strict=True))
    data["sensors"] = table[:, :3] + SIGMA * generator.standard_normal((DURATION, 3))
    return data


def follow(data: dict, scale: float, seed: int, fails_at=None, bias: float = 0.0) -> dict:
    """Run the twin along the sensors; (times, members) of every hidden quantity and output."""
    first = data["sensors"][0]
    twin = Twin(
        MEMBERS, first[0], first[1], seed=seed, outlet_bias=bias, first_sigma=tuple(SIGMA[:2]),
        noise={n: v * scale for n, v in NOISE.items()},
        walks={n: PARAMETERS[n][2] * scale for n in PARAMETERS},
    )
    kept = {name: [] for name in (*HIDDEN, "power", "inlet", "outlet")}
    for index, sensors in enumerate(data["sensors"]):
        if index:
            twin.step(DT)
        read = sensors.copy()
        if fails_at is not None and (index + 1) * DT > fails_at:
            read[2] = np.nan
        if index:  # the first reading has set the start
            twin.assimilate(read, SIGMA)
        out = twin.outputs()
        for name, values in kept.items():
            values.append(out.get(name, twin.state.get(name)).copy())
    return {name: np.array(values) for name, values in kept.items()}


def counted(data_or_run: dict, name: str) -> np.ndarray:
    return data_or_run[name][int(FIRST / DT) :: int(EVERY / DT)]


def offsets(cases: list, scale: float, bias: float) -> dict:
    """Mean of truth minus twin mean, and the deviation the ensemble does not already have."""
    differences = {name: [] for name in HIDDEN}
    own = {name: [] for name in HIDDEN}
    for seed, data in enumerate(cases):
        run = follow(data, scale, seed, bias=bias)
        for name in HIDDEN:
            differences[name].append(counted(data, name) - counted(run, name).mean(axis=1))
            own[name].append(counted(run, name).var(axis=1))
    return {
        n: (np.mean(v), np.sqrt(max(np.var(v) - np.mean(own[n]), 0.0)))
        for n, v in differences.items()
    }


def coverage(cases, scale, offset, bias, fails_at=None) -> tuple[dict, dict, dict]:
    """Share of the counted times with the truth inside the 95 % interval, the rms error, and
    the standard error of the share from resampling whole cases. `offset` None: the raw filter."""
    generator = np.random.default_rng(7)
    inside = {name: [] for name in HIDDEN}
    error = {name: [] for name in HIDDEN}
    if fails_at is not None:
        inside["outlet_after_failure"], error["outlet_after_failure"] = [], []
    for seed, data in enumerate(cases):
        run = follow(data, scale, seed, fails_at, bias)
        for name in HIDDEN:
            members = counted(run, name)
            mean, deviation = (0.0, 0.0) if offset is None else offset[name]
            spread = members + mean + deviation * generator.standard_normal(members.shape)
            low, high = np.percentile(spread, [2.5, 97.5], axis=1)
            actual = counted(data, name)
            inside[name].append((actual >= low) & (actual <= high))
            error[name].append(actual - spread.mean(axis=1))
        if fails_at is not None:
            after = slice(int(fails_at / DT), None)
            members = run["outlet"][after]
            low, high = np.percentile(members, [2.5, 97.5], axis=1)
            actual = data["outlet"][after]
            inside["outlet_after_failure"].append((actual >= low) & (actual <= high))
            error["outlet_after_failure"].append(actual - members.mean(axis=1))
    resample = np.random.default_rng(3).integers(0, len(cases), (1000, len(cases)))
    return (
        {n: float(np.mean(v)) for n, v in inside.items()},
        {n: float(np.sqrt(np.mean(np.square(v)))) for n, v in error.items()},
        {n: float(np.array([x.mean() for x in v])[resample].mean(axis=1).std())
         for n, v in inside.items()},
    )


def recorded(data: dict, seed: int) -> tuple[float, float]:
    """The feedback factor from the whole record: rods known, with an error in their worth."""
    worth = 1 + WORTH_ERROR * np.random.default_rng(seed + 5000).standard_normal()
    power, inlet, _ = data["sensors"].T
    return fit_feedback(power, inlet, worth * data["reactivity"], SIGMA[0], DT)


def feedback_lines(calibration: list, test: list) -> list[str]:
    """Offset and deviation of the fitted factor from the calibration cases, then the test."""
    with ProcessPoolExecutor() as pool:
        fits = np.array(list(pool.map(recorded, calibration + test, [*CALIBRATION, *TEST])))[:, 0]
    actual = np.array([d["feedback"][0] for d in calibration + test])
    apart, count = fits - actual, len(calibration)
    offset, deviation = apart[:count].mean(), apart[:count].std(ddof=1)
    error = apart[count:] - offset
    prior = actual[count:] - actual[:count].mean()
    wide = stats.t.ppf(0.975, count - 1) * np.sqrt(1 + 1 / count) * deviation
    return [
        "\n[feedback_from_record]  # rods known; same calibration and test cases",
        f"offset = {offset:.3g}\noffset_deviation = {deviation:.3g}",
        f"rms_error = {np.sqrt(np.mean(error**2)):.3g}",
        f"rms_error_without_offset = {np.sqrt(np.mean(apart[count:] ** 2)):.3g}",
        f"rms_error_constant_guess = {np.sqrt(np.mean(prior**2)):.3g}",
        f"correlation = {np.corrcoef(fits[count:], actual[count:])[0, 1]:.3g}",
        f"coverage = {np.mean(np.abs(error) < wide):.3g}  # of a 95 % interval",
    ]


# random walks of flow and sink and a factor on the process noise, tried on the MSRE data
WALKS = tuple(
    (flow, sink, noise)
    for flow in (0.001, 0.003, 0.01, 0.02)
    for sink in (0.006, 0.01, 0.02, 0.04)
    for noise in (0.3, 1.0, 3.0)
)
PREDICTED_AFTER = 10800.0  # s; the walks are chosen on the readings up to here


def convection(walks: tuple, fails_at: float | None = None, seed: int = 11) -> tuple:
    """The MSRE natural convection test with U-233: flow and heat sink are unknown. Returns the
    log likelihood of the outlet readings up to PREDICTED_AFTER, one step ahead, and the rows."""
    data = tomllib.loads(
        (files("minor.data") / "benchmarks" / "msre_convection.toml").read_text("utf-8")
    )
    time = np.array(data["time"], dtype=float)
    sensors = np.stack(
        [data["power"], data["inlet_temperature"], data["outlet_temperature"]], axis=1
    )
    sigma = np.array([data["power_sigma"], data["temperature_sigma"], data["temperature_sigma"]])
    flow, sink, noise = walks
    twin = Twin(MEMBERS, sensors[0, 0], sensors[0, 1], seed=seed, reactor="msre_u233",
                flow=0.001, flow_deviation=0.3, natural_circulation=True, learn_feedback=True,  # rods fixed
                noise={n: v * noise for n, v in NOISE.items()},
                walks={"flow": flow, "sink": sink, "reactivity": 1e-6})
    step = 10.0
    rows, likelihood = [], 0.0
    for index in range(1, len(time)):
        for _ in range(int((time[index] - time[index - 1]) / step)):
            twin.step(step)
        read = sensors[index].copy()
        if fails_at is not None and time[index] > fails_at:
            read[2] = np.nan
        outlet = twin.outputs()["outlet"]
        low, high = np.percentile(outlet, [2.5, 97.5])
        rows.append((time[index], sensors[index, 2], outlet.mean(), low, high))
        if time[index] <= PREDICTED_AFTER:
            variance = outlet.var() + sigma[2] ** 2
            missed = (sensors[index, 2] - outlet.mean()) ** 2 / variance
            likelihood -= 0.5 * (np.log(2 * np.pi * variance) + missed)
        twin.assimilate(read, sigma)
    return float(likelihood), rows


def main():
    with ProcessPoolExecutor() as pool:
        calibration = list(pool.map(truth, CALIBRATION))
        test = list(pool.map(truth, TEST))
    # what the outlet of L1 reads above 2 fuel - inlet of L0
    bias = float(np.mean([d["outlet"] - 2 * d["fuel"] + d["inlet"] for d in calibration]))
    scores = {}
    for scale in SCALES:
        offset = offsets(calibration, scale, bias)
        # scored without the offsets: fitted on these very cases, they would hide a narrow filter
        share, _, _ = coverage(calibration, scale, None, bias)
        short = [max(0.95 - v, 0.0) for n, v in share.items() if n != "feedback"]
        scores[scale] = (np.mean(short), offset)
        print(f"noise x {scale}: calibration coverage, filter alone {share}", flush=True)
    scale = min(scores, key=lambda s: scores[s][0])
    offset = scores[scale][1]
    share, error, deviation = coverage(test, scale, offset, bias)
    raw_share, raw_error, _ = coverage(test, scale, None, bias)
    failed_share, failed_error, _ = coverage(test, scale, offset, bias, fails_at=FAILS_AT)
    # a guess that looks at no sensor: the mean of the calibration cases
    guess = {n: np.mean([counted(d, n) for d in calibration]) for n in HIDDEN}
    guess_error = {
        n: float(np.sqrt(np.mean([(counted(d, n) - guess[n]) ** 2 for d in test]))) for n in HIDDEN
    }

    def table(values, digits=3):
        return "{" + ", ".join(f"{n} = {v:.{digits}g}" for n, v in values.items()) + "}"

    lines = [
        "# Written by run.py. coverage: share of times with the truth in the 95 % interval.",
        f"calibration_cases = {len(calibration)}\ntest_cases = {len(test)}",
        f"noise_scale = {scale}",
        f"outlet_bias_K = {bias:.3g}",
        f"offset_mean = {table({n: v[0] for n, v in offset.items()})}",
        f"offset_deviation = {table({n: v[1] for n, v in offset.items()})}",
        f"coverage = {table(share)}",
        f"rms_error = {table(error)}",
        f"coverage_standard_error = {table(deviation, 2)}",
        f"coverage_raw_filter = {table(raw_share)}",
        f"rms_error_raw_filter = {table(raw_error)}",
        f"rms_error_constant_guess = {table(guess_error)}",
        f"coverage_outlet_sensor_failed = {table(failed_share)}",
        f"rms_error_outlet_sensor_failed = {table(failed_error)}",
    ]
    lines += feedback_lines(calibration, test)
    with ProcessPoolExecutor() as pool:
        fits = [likelihood for likelihood, _ in pool.map(convection, WALKS)]
    walks = WALKS[int(np.argmax(fits))]
    lines += [f"\nconvection_walks_flow_sink_noise = {list(walks)}"]
    lines[-1] += "  # most likely before 10800 s"
    for label, fails_at in (("convection", None), ("convection_outlet_failed", PREDICTED_AFTER)):
        _, rows = convection(walks, fails_at)
        rows = np.array(rows)
        after = rows[:, 0] > PREDICTED_AFTER
        _, actual, mean, low, high = rows[after].T
        last = rows[np.flatnonzero(after) - 1, 1]  # the reading before
        if fails_at is not None:
            last = np.full(actual.shape, rows[rows[:, 0] <= fails_at, 1][-1])
        lines += [
            f"\n[{label}]  # MSRE data, predictions one step ahead after t = 10800 s",
            f"coverage = {np.mean((actual >= low - 1.2) & (actual <= high + 1.2)):.3f}"
            "  # interval widened by 2 sigma of the sensor",
            f"rms_error_K = {np.sqrt(np.mean((actual - mean) ** 2)):.3g}",
            f"mean_half_width_K = {np.mean(high - low) / 2:.3g}",
            f"rms_error_last_reading_K = {np.sqrt(np.mean((actual - last) ** 2)):.3g}",
        ]
        others = []
        for seed in (12, 13, 14):
            _, again = convection(walks, fails_at, seed)
            _, actual, mean = np.array(again)[after, :3].T
            others.append(float(np.sqrt(np.mean((actual - mean) ** 2))))
        lines += [f"rms_error_other_seeds_K = [{', '.join(f'{v:.3g}' for v in others)}]"]
    (HERE / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
