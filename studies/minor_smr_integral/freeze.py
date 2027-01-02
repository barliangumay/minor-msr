"""Search over the whole layout, and its limits when the data are uncertain. Writes freeze_search.toml and freeze_spread.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/freeze.py --search     about 20 minutes on three processes
    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/freeze.py --spread     about 10 minutes

Targets F1 and F2: docs/design/design-review.md, thirty-fourth round.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import tomllib  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import differential_evolution  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import decided  # noqa: E402

from minor.design import integral  # noqa: E402

WORKERS = int(os.environ.get("WORKERS", 3))
# part, key, low, high, whole number
FREE = [("exchanger", "modules", 5, 8, True), ("exchanger", "tube_speed", 2.0, 4.5, False), ("exchanger", "columns", 10, 24, True), ("exchanger", "first_coil", 0.30, 0.60, False),
        ("exchanger", "across_ratio", 1.25, 1.6, False), ("exchanger", "along_ratio", 1.25, 1.6, False), ("ducts", "riser", 0.36, 0.55, False), ("ducts", "return_pipe", 0.13, 0.22, False),
        ("vessel", "standoff", 0.002, 0.008, False), ("vessel", "head_depth_share", 0.2, 0.4, False), ("operation", "outlet_temperature", 930.0, 943.3, False)]
GRAPHITE = (1008.9, 939.8, 1.15, 1013.0)  # K in operation with its doubts at this outlet, K for each K of the outlet, limit (rounds 2 and 33)
CIRCLE = 1.75  # m, of the modules
# spread of the inputs, both sides, flat; the first seven as in uncertain.py
RANGE = {"fuel_conductivity": 0.25, "fuel_density": 0.01, "fuel_heat_capacity": 0.05, "fuel_viscosity": 0.10, "heat_transfer": 0.15, "losses": 0.15, "decay_heat": 0.10,
         "emissivity": 0.10, "graphite_density": 0.02, "strength": 0.05}
RUNS, SEED = 59, 34


def with_values(values) -> dict:
    choices = copy.deepcopy(integral.load_choices())
    pipe = lambda c: c["exchanger"]["modules"] * c["ducts"]["return_pipe"] ** 2  # noqa: E731
    before = pipe(choices)
    for (part, key, *_, whole), value in zip(FREE, values, strict=True):
        choices[part][key] = round(value) if whole else float(value)
    choices["internals"]["mouth_loss"] *= (before / pipe(choices)) ** 2  # goes with the square of the speed in the pipes
    return choices


def fits(built: dict, choices: dict) -> dict[str, tuple[float, float]]:
    """What the drawing asks for besides the limits: room round each module, m, and the graphite in operation, K."""
    size, web = built["size"], choices["internals"]["web_wall"]
    half = size["module"] / 2
    room = min(CIRCLE * math.sin(math.pi / size["modules"]) - web / 2 - half, CIRCLE - half - size["riser"] / 2, size["skirt"] - CIRCLE - half)
    peak, at, slope, limit = GRAPHITE
    return {"module_against_its_neighbours": (half, half + room), "graphite_in_operation": (peak + slope * (choices["operation"]["outlet_temperature"] - at), limit)}


def tightness(checks: dict) -> dict[str, float]:
    """Room to each limit as a share of it; for temperatures 100 K count as the whole."""
    warm = ("graphite_without_power", "concrete_warm", "tank_temperature", "graphite_in_operation")
    return {n: (limit - value) / (100.0 if n.startswith(warm) else limit) for n, (value, limit) in checks.items() if math.isfinite(value)}


def quick(values) -> tuple[float, dict[str, float]]:
    """Salt outside the core, and the room to the limits that need neither the drain nor the seven days without power."""
    warnings.simplefilter("ignore")
    choices = with_values(values)
    full = integral.cool_down, integral.without_power
    integral.cool_down = lambda *a, **k: {"peak": 0.0}
    integral.without_power = lambda *a, **k: {"peak": 0.0, "wall_peak": 0.0}
    try:
        built = integral.work_out(choices)
        checks = built["checks"] | fits(built, choices)
        head = decided.vessel_ends.dished_head(built["pressure"], built["size"]["inner"], built["size"]["head"], decided.creep.allowable(decided.HOT) * choices["vessel"]["weld_efficiency"])
        checks["lower_head"] = (head["needed"] + choices["vessel"]["corrosion"], built["size"]["head_wall"])
        shaken = decided.earthquake_study.work(built, choices)
        checks |= {"wave_in_the_tank": (shaken["tank"]["wave"], shaken["tank"]["free"]), "held_graphite_in_the_earthquake": (shaken["graphite"]["stress"], choices["vessel"]["allowable_stress"]),
                   "module_in_the_earthquake": (shaken["module_hung_from_its_shell"]["stress"], shaken["module_hung_from_its_shell"]["allowed_1.5"])}
        leak = decided.containment.vessel_leak(choices["guard"]["gap"], built)
        checks["core_covered_after_a_vessel_leak"] = (leak["top_of_the_core"], leak["level"])
    except (ValueError, RuntimeError, ZeroDivisionError):
        return 1e3, {"no_solution": -10.0}
    finally:
        integral.cool_down, integral.without_power = full
    # the wall is rounded up to whole millimetres, so its room says nothing
    room = {n: r for n, r in tightness(checks).items() if n != "wall_needed"}
    return built["outside"], room


LEAST = 0.0


def goal(values) -> float:
    outside, room = quick(values)
    return outside + 200 * sum(max(LEAST - r, 0) for r in room.values())


def least_room() -> tuple[float, float, str]:
    now = [integral.load_choices()[p][k] for p, k, *_ in FREE]
    outside, room = quick(now)
    name = min(room, key=room.get)
    return outside, room[name], name


def _start(least):
    global LEAST
    LEAST = least


def search() -> list[str]:
    outside, least, name = least_room()
    lines = ["# Written by freeze.py --search. Salt in m3, sizes in m, temperatures in K; room: share of the limit that is left, 100 K count as the whole.",
             "\n[present]", f"outside = {outside:.4g}", f"least_room = {least:.4g}", f'in = "{name}"', *(f"{k} = {integral.load_choices()[p][k]:.5g}" for p, k, *_ in FREE)]
    for title, asked in (("as_much_room", least), ("no_room", 0.0)):
        _start(asked)
        found = []
        for seed in (1, 2):
            with ProcessPoolExecutor(WORKERS, initializer=_start, initargs=(asked,)) as pool:
                result = differential_evolution(goal, [(a, b) for _, _, a, b, _ in FREE], integrality=[w for *_, w in FREE], seed=seed, popsize=4, maxiter=45, tol=1e-4,
                                                polish=False, updating="deferred", workers=pool.map)
            found.append(result)
            print(title, seed, result.fun, result.nfev, [round(float(x), 4) for x in result.x], flush=True)
        best = min(found, key=lambda r: r.fun)
        choices = with_values(best.x)
        value, room = quick(best.x)
        built, full = integral.work_out(choices), decided.limits(choices)
        full |= fits(built, choices)
        missed = [n for n, (v, limit) in full.items() if v > limit]
        lines += [f"\n[{title}]", f"outside = {value:.4g}", f"other_seed = {max(r.fun for r in found):.4g}", f"layouts = {sum(r.nfev for r in found)}", f"gain = {1 - value / outside:.4g}",
                  f"missed = {missed}".replace("'", '"'), f"pump_head = {built['pump_head']:.4g}", f"cover = {built['size']['cover']:.4g}", f"tubes = {built['size']['tubes']}",
                  f"steel_t = {built['masses']['steel'] / 1e3:.4g}", *(f"{k} = {choices[p][k]:.5g}" for p, k, *_ in FREE),
                  f"\n[{title}.room]", *(f"{n} = {r:.3g}" for n, r in sorted(tightness(full).items(), key=lambda x: x[1])[:8])]
        (HERE / "freeze_search.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def drawn() -> list[dict[str, float]]:
    dice = np.random.default_rng(SEED)
    table = {n: 1 + dice.uniform(-r, r, RUNS) for n, r in RANGE.items()}
    return [{n: float(v[i]) for n, v in table.items()} for i in range(RUNS)]


def one(by: dict[str, float], choices: dict | None = None) -> dict[str, tuple[float, float]]:
    """The limits of the layout as built, with other data."""
    from uncertain import other

    warnings.simplefilter("ignore")
    choices = copy.deepcopy(choices or integral.load_choices())
    wall = integral.work_out(choices)["size"]["wall"]
    coil = integral.size_coil(choices, integral.load_limits() | choices["operation"])[0]
    kept = {n: getattr(integral, n) for n in ("load_salt", "size_coil", "afterheat", "GRAPHITE_DENSITY", "pipe_drop", "tube_drop", "friction", "_core_drop", "NITROGEN", "build_cooler", "hot_wall")}
    strength = decided.creep.allowable
    try:
        integral.load_salt = lambda name: other(kept["load_salt"](name), "fuel", by) if name == "msre_fuel" else kept["load_salt"](name)
        integral.afterheat = lambda *a: by["decay_heat"] * kept["afterheat"](*a)
        integral.NITROGEN = replace(kept["NITROGEN"], conductivity=kept["NITROGEN"].conductivity * by["heat_transfer"])  # all films of the gas go with it
        integral.build_cooler = lambda choices: replace(kept["build_cooler"](choices), gas=integral.NITROGEN)
        integral.GRAPHITE_DENSITY = kept["GRAPHITE_DENSITY"] * by["graphite_density"]
        for n in ("pipe_drop", "tube_drop", "friction", "_core_drop"):
            setattr(integral, n, lambda *a, _law=kept[n], **k: by["losses"] * _law(*a, **k))
        decided.creep.allowable = lambda *a, **k: by["strength"] * strength(*a, **k)

        def built_coil(choices, limits):
            """The coil keeps its length."""
            other_coil, duty = kept["size_coil"](choices, limits)
            share = by["losses"] * coil.length / other_coil.length
            return coil, duty | {n: share * duty[n] for n in ("tube_drop", "shell_drop")}

        integral.size_coil = built_coil
        integral.hot_wall = lambda *a: kept["hot_wall"](*a) | {"wall": wall}  # built, and not made thicker for other data
        choices["vessel"]["allowable_stress"] *= by["strength"]
        choices["air"]["emissivity"] *= by["emissivity"]
        choices["internals"]["mouth_loss"] *= by["losses"]
        return decided.limits(choices)
    finally:
        for n, v in kept.items():
            setattr(integral, n, v)
        decided.creep.allowable = strength


def spread() -> list[str]:
    draws = drawn()
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(one, draws))
    plain = decided.limits()
    week = tomllib.loads((HERE / "week.toml").read_text(encoding="utf-8"))  # same draws, model in cells, run before this
    for case, end in (("draws_one_loop", ""), ("draws_fault", "_one_cooler_lost")):
        for part in ("graphite", "wall"):
            for row, value in zip(rows, week[case][part], strict=True):
                row[f"{part}_without_power{end}"] = (value, plain[f"{part}_without_power{end}"][1])
    columns = np.array([[d[n] - 1 for n in RANGE] for d in draws])
    lines = ["# Written by freeze.py --spread. Share of the limit that is used: the plain layout, the median and the worst of 59 draws; which input moves it most.",
             "[range]", *(f"{n} = {r}" for n, r in RANGE.items())]
    for name, (value, limit) in plain.items():
        used = np.array([r[name][0] / r[name][1] for r in rows])
        fit = np.linalg.lstsq(np.c_[np.ones(RUNS), columns], used, rcond=None)[0][1:] * np.array(list(RANGE.values()))
        most = list(RANGE)[int(abs(fit).argmax())]
        lines += [f"\n[limit.{name}]", f"value = {value:.5g}", f"limit = {limit:.5g}", f"used = {value / limit:.4g}", f"median = {np.median(used):.4g}", f"worst = {used.max():.4g}",
                  f"worst_value = {max(r[name][0] for r in rows):.5g}", f"missed_in = {int((used > 1).sum())}", f"met = {str(bool(used.max() <= 1)).lower()}", f'moved_by = "{most}"',
                  f"by = {abs(fit).max():.3g}"]
    (HERE / "freeze_spread.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--search", action="store_true")
    options.add_argument("--spread", action="store_true")
    asked = options.parse_args()
    if asked.search:
        print("\n".join(search()))
    if asked.spread:
        print("\n".join(spread()))
