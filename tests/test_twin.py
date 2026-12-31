"""Ensemble Kalman filter and the L0 twin of the MSRE."""

import importlib.util
import tomllib
from pathlib import Path

import numpy as np
import pytest

from minor.twin.enkf import update
from minor.twin.feedback import core_power, fit_feedback
from minor.twin.msre import Twin


def test_the_update_reproduces_the_linear_gaussian_posterior():
    generator = np.random.default_rng(1)
    states = generator.normal([1.0, 2.0], [2.0, 1.0], size=(40000, 2))
    new = update(states, states[:, :1], np.array([4.0]), np.array([1.0]), generator)
    # prior var 4, noise var 1: mean 1 + 4/5 * 3, variance 4/5
    assert new[:, 0].mean() == pytest.approx(3.4, abs=0.03)
    assert new[:, 0].var() == pytest.approx(0.8, abs=0.02)
    assert new[:, 1].mean() == pytest.approx(2.0, abs=0.03)


def test_a_failed_sensor_is_left_out():
    generator = np.random.default_rng(2)
    states = generator.normal(0.0, 1.0, size=(200, 2))
    observed = states.copy()
    new = update(states, observed, np.array([5.0, np.nan]), np.array([0.1, 0.1]), generator)
    assert np.isfinite(new).all() and new[:, 0].mean() > 4
    assert np.array_equal(update(states, observed, np.full(2, np.nan), np.ones(2), generator), states)


def test_the_twin_starts_steady_and_stays_there():
    twin = Twin(members=4, power=8e6, inlet=908.0, spread=False)
    first = twin.outputs()
    for _ in range(200):
        twin.step(1.0)
    last = twin.outputs()
    for name in ("power", "inlet", "outlet", "graphite"):
        assert last[name] == pytest.approx(first[name], rel=1e-8), name
    assert first["power"] == pytest.approx(8e6)
    assert first["inlet"] == pytest.approx(908.0)


def test_inserted_reactivity_raises_power_and_feedback_stops_it():
    twin = Twin(members=2, power=8e6, inlet=908.0, spread=False)
    twin.state["reactivity"][:] = 2e-4
    powers = []
    for _ in range(600):
        twin.step(1.0)
        powers.append(twin.outputs()["power"][0])
    assert max(powers) > 8.2e6 and abs(powers[-1] - powers[-50]) < 2e4


def test_the_filter_finds_an_unknown_reactivity_from_noisy_sensors():
    truth = Twin(members=1, power=8e6, inlet=908.0, spread=False)
    truth.state["reactivity"][:] = 0.0
    twin = Twin(members=100, power=8e6, inlet=908.0, seed=3)
    generator = np.random.default_rng(4)
    sigma = np.array([8e4, 0.5, 0.5])
    for step in range(400):
        if step == 100:
            truth.state["reactivity"][:] = 3e-4
        truth.step(1.0)
        out = truth.outputs()
        sensors = np.array([out["power"][0], out["inlet"][0], out["outlet"][0]])
        twin.step(1.0)
        twin.assimilate(sensors + sigma * generator.standard_normal(3), sigma)
    assert twin.state["reactivity"].mean() == pytest.approx(3e-4, abs=0.6e-4)


def test_sink_and_flow_stay_positive_and_a_very_slow_flow_is_allowed():
    twin = Twin(members=50, power=4e3, inlet=898.7, seed=5, reactor="msre_u233",
                flow=0.002, walks={"flow": 0.01, "sink": 0.01})
    for _ in range(50):
        twin.step(10.0)
    twin.assimilate([2e4, 898.0, 912.0], [3e3, 0.6, 0.6])
    for name in ("flow", "sink", "power"):
        assert (twin.state[name] > 0).all(), name
    assert twin.state["flow"].mean() < 0.1


def test_a_long_step_keeps_the_power_positive():
    twin = Twin(members=3, power=2e4, inlet=898.7, reactor="msre_u233", flow=0.002, spread=False)
    twin.state["reactivity"][:] = 2e-3
    for _ in range(30):
        twin.step(10.0)
        assert (twin.state["power"] > 0).all()


def test_the_outlet_bias_of_the_sensor_is_added():
    plain = Twin(members=2, power=8e6, inlet=908.0, spread=False)
    biased = Twin(members=2, power=8e6, inlet=908.0, spread=False, outlet_bias=1.5)
    assert biased.outputs()["outlet"] == pytest.approx(plain.outputs()["outlet"] + 1.5)


def test_a_member_far_above_critical_stays_finite_and_positive():
    twin = Twin(members=2, power=2e4, inlet=898.7, reactor="msre_u233", flow=0.002, spread=False)
    twin.state["reactivity"][:] = 0.05
    for _ in range(20):
        twin.step(10.0)
        assert np.isfinite(twin.state["power"]).all() and (twin.state["power"] > 0).all()


def test_the_twin_learns_a_temperature_rise_its_design_data_does_not_give():
    twin = Twin(members=100, power=8e6, inlet=908.0, seed=1)
    rise = 0.9 * (twin.outputs()["outlet"].mean() - 908.0)
    for _ in range(200):
        twin.step(1.0)
        twin.assimilate([8e6, 908.0, 908.0 + rise], [8e4, 0.5, 0.5])
    out = twin.outputs()
    assert out["outlet"].mean() - out["inlet"].mean() == pytest.approx(rise, abs=0.5)


def test_no_correction_can_turn_the_temperature_feedback_positive(monkeypatch):
    # an update that pushes every number down by one, as a surprising measurement can
    monkeypatch.setattr("minor.twin.msre.update", lambda states, *_: states - 1.0)
    twin = Twin(members=5, power=8e6, inlet=908.0, seed=2)
    twin.assimilate([8e6, 908.0, 935.0], [8e4, 0.5, 0.5])
    for name in ("feedback", "sink", "flow", "power"):
        assert (twin.state[name] > 0).all(), name


def test_recorded_validation():
    path = Path(__file__).parents[1] / "validation" / "twin" / "results.toml"
    r = tomllib.loads(path.read_text(encoding="utf-8"))
    for name in ("graphite", "fuel", "reactivity", "sink"):
        assert r["coverage"][name] > 0.85
        assert r["rms_error"][name] < r["rms_error_constant_guess"][name], name
    # not learned from the sensors: no better than the mean of the calibration cases
    assert r["rms_error"]["feedback"] > 0.8 * r["rms_error_constant_guess"]["feedback"]
    fit = r["feedback_from_record"]
    assert fit["rms_error"] < 0.6 * fit["rms_error_constant_guess"]
    assert fit["correlation"] > 0.8 and fit["coverage"] > 0.9
    assert r["coverage_outlet_sensor_failed"]["outlet_after_failure"] > 0.9
    # the recorded reading is already at the digitisation noise; the twin is held to near it
    held = r["convection"]
    assert held["rms_error_K"] < 1.5 * held["rms_error_last_reading_K"]
    lost = r["convection_outlet_failed"]
    assert lost["rms_error_K"] < lost["rms_error_last_reading_K"]


def test_one_member_cannot_be_filtered():
    with pytest.raises(ValueError, match="members"):
        update(np.zeros((1, 2)), np.zeros((1, 1)), np.array([1.0]), np.array([1.0]),
               np.random.default_rng(0))


def test_the_first_reading_is_not_taken_as_exact():
    twin = Twin(members=500, power=8e6, inlet=908.0, first_sigma=(8e4, 0.5), seed=1)
    out = twin.outputs()
    assert out["power"].std() == pytest.approx(8e4, rel=0.1)
    assert out["inlet"].std() == pytest.approx(0.5, rel=0.1)


def test_without_any_sensor_the_interval_grows():
    twin = Twin(members=200, power=8e6, inlet=908.0, seed=1)
    for _ in range(20):
        twin.step(1.0)
        twin.assimilate([8e6, 908.0, 935.0], [8e4, 0.5, 0.5])
    before = twin.outputs()["outlet"].std()
    for _ in range(300):
        twin.step(1.0)
        twin.assimilate([np.nan] * 3, [8e4, 0.5, 0.5])
    assert twin.outputs()["outlet"].std() > 3 * before


def test_the_sensors_do_not_correct_the_feedback_factor():
    # one reactivity and one temperature change cannot separate it from the inserted reactivity
    twin = Twin(members=50, power=8e6, inlet=908.0, seed=6)
    drawn = twin.state["feedback"].copy()
    for _ in range(100):
        twin.step(1.0)
        twin.assimilate([9e6, 908.0, 940.0], [8e4, 0.5, 0.5])
    assert np.array_equal(twin.state["feedback"], drawn)
    assert drawn.std() > 0.1


def test_with_the_rods_known_to_be_fixed_the_feedback_factor_is_corrected():
    twin = Twin(members=50, power=8e6, inlet=908.0, seed=6, learn_feedback=True)
    drawn = twin.state["feedback"].copy()
    for _ in range(100):
        twin.step(1.0)
        twin.assimilate([9e6, 908.0, 940.0], [8e4, 0.5, 0.5])
    assert not np.allclose(twin.state["feedback"], drawn)


def test_in_natural_circulation_the_flow_follows_the_temperature_rise():
    twin = Twin(members=2, power=2e4, inlet=898.7, reactor="msre_u233", flow=0.002,
                spread=False, natural_circulation=True)

    def ratio():
        out = twin.outputs()
        return out["flow"][0] / (out["outlet"][0] - out["inlet"][0]) ** 0.57, out["flow"][0]

    first, start = ratio()
    assert start == pytest.approx(0.002)
    twin.state["reactivity"][:] = 1e-3
    for _ in range(2000):
        twin.step(10.0)
    last, end = ratio()
    assert end > 1.02 * start
    assert last == pytest.approx(first, rel=1e-9)


def test_the_interval_covers_hidden_temperatures_on_new_cases():
    """Runs the calibration and coverage of validation/twin/run.py on a few cases."""
    path = Path(__file__).parents[1] / "validation" / "twin" / "run.py"
    spec = importlib.util.spec_from_file_location("twin_validation", path)
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    calibration, test = [run.truth(s) for s in (0, 1)], [run.truth(s) for s in (300, 301)]
    offset = run.offsets(calibration, 2.0, 0.0)
    share, error, _ = run.coverage(test, 2.0, offset, 0.0)
    for name in ("fuel", "sink"):
        assert share[name] > 0.8, name
    assert error["fuel"] < 1.0


def test_synthetic_plant_of_the_validation_starts_steady():
    # scaled after the start, the coefficients put a hidden step in the data (57 % in power)
    path = Path(__file__).parents[1] / "validation" / "twin" / "run.py"
    spec = importlib.util.spec_from_file_location("twin_validation", path)
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    simulation = run.plant(feedback=0.8)
    before = simulation.fields["power"].values[0]
    for _ in range(10):
        simulation.step(1.0)
    assert simulation.fields["power"].values[0] == pytest.approx(before, rel=1e-6)


def _record(factor, seconds=400, noise=0.0):
    """Readings of the core model itself: a rod step and an inlet that warms up."""
    time = np.arange(seconds, dtype=float)
    inserted = np.where(time > 100, 2e-4, 0.0)
    inlet = 908.0 + 4.0 * np.clip((time - 250) / 50, 0, 1)
    generator = np.random.default_rng(3)
    power = core_power(factor, 8e6, inlet, inserted, 1.0)
    return (power + 8e4 * noise * generator.standard_normal(seconds),
            inlet + 0.5 * noise * generator.standard_normal(seconds), inserted)


@pytest.mark.parametrize("factor", [0.8, 1.25])
def test_feedback_factor_is_found_with_known_rods(factor):
    found, deviation = fit_feedback(*_record(factor, noise=1.0), 8e4, 1.0)
    assert found == pytest.approx(factor, abs=0.05)
    assert 0 < deviation < 0.05


def test_core_model_follows_the_twin():
    twin = Twin(1, 8e6, 908.0, spread=False)
    twin.state["reactivity"][:] = 1e-4
    powers, inlets = [8e6], [908.0]
    for _ in range(120):
        twin.step(1.0)
        powers.append(twin.state["power"][0])
        inlets.append(twin.state["inlet"][0])
    inserted = np.full(121, 1e-4)
    inserted[0] = 0.0
    np.testing.assert_allclose(core_power(1.0, 8e6, inlets, inserted, 1.0), powers, rtol=1e-9)


def test_a_record_with_a_gap_or_too_short_is_refused():
    power, inlet, inserted = _record(1.0)
    broken = inlet.copy()
    broken[50] = np.nan
    with pytest.raises(ValueError, match="gaps"):
        fit_feedback(power, broken, inserted, 8e4, 1.0)
    with pytest.raises(ValueError, match="record"):
        fit_feedback(power[:40], inlet[:40], inserted[:40], 8e4, 1.0)
    with pytest.raises(ValueError, match="one value per reading"):
        fit_feedback(power, inlet[:-1], inserted, 8e4, 1.0)


def test_natural_flow_follows_the_turbulent_law():
    twin = Twin(1, 2e4, 898.7, spread=False, reactor="msre_u233", flow=0.002,
                natural_circulation=True)
    start = twin._flow()[0]
    twin.state["fuel"] = twin.state["inlet"] + twin.first_rise  # the rise doubles
    assert twin._flow()[0] / start == pytest.approx(2**0.57)
    twin.state["fuel"] = twin.state["inlet"].copy()  # no rise left
    assert 0 < twin._flow()[0] < start


def test_a_drawn_rise_below_zero_gives_no_nan():
    """First guesses around a low power can give some members a negative core rise."""
    twin = Twin(200, 4.1e3, 885.0, reactor="msre_u233", natural_circulation=True,
                first_sigma=(8e4, 0.5))
    assert np.all(np.isfinite(twin._flow()))


def test_the_twin_weights_the_rise_made_by_heat():
    def after(weights=None):
        twin = Twin(1, 8e6, 908.0, spread=False, reactor="msre_l2")
        if weights:
            twin.weights = weights
        twin.state["reactivity"] = twin.state["reactivity"] + 5e-4
        for _ in range(600):
            twin.step(1.0)
        return twin.state["power"][0]

    assert after() < after((1.0, 1.0))  # salt and graphite count for more than their means


def test_a_colder_sink_never_lowers_the_power_of_a_weighted_twin():
    twin = Twin(1, 8e6, 908.0, spread=False, reactor="msre_l2")
    twin.sink_temperature -= 40
    lowest = 1.0
    for _ in range(300):
        twin.step(1.0)
        lowest = min(lowest, twin.state["power"][0] / 8e6)
    assert lowest > 0.999
