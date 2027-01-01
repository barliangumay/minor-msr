"""Transients with the coefficients and delayed neutrons of the salt of 30 years. Writes old_salt.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/old_salt.py [coarse | curves]

`coarse`: coefficients of the burnup run itself, except in year 1; writes old_salt_coarse.toml.
`curves`: a few runs step by step, for the figures of paper 8, section 3.1; writes old_salt_curves.npz.
A few minutes on WORKERS processes, eight if not set. Targets O1 to O5: docs/design/design-review.md.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import math  # noqa: E402
import sys  # noqa: E402
import tomllib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from minor.design.integral import build, load_operation  # noqa: E402
from minor.design.integral_plant import block, integral_plant, integral_thermal  # noqa: E402

HERE = Path(__file__).parent
COARSE = sys.argv[1:] == ["coarse"]
BURNUP = "long_life_purge10_vessel3"
AGES = (0, 1, 5.5, 16.5, 30)
STEP, LAST = 0.5, 600.0  # s
FALL, LEFT = 30.0, 0.05  # s for the steam to fall, and what is left of it
RODS, RODS_IN = -0.025, 13.6  # held by five rods at the least, less than in rods.toml; s to fall
CUTBACK, SHUTDOWN = (load_operation()[k] for k in ("steam_cutback_delay", "steam_loss_shutdown_delay"))
# rules that came out of this study and were accepted on 30 December 2026
COOLANT_CUTBACK, PUMP_SHUTDOWN, PORTION = (load_operation()[k] for k in ("coolant_stop_cutback_delay", "pump_stop_shutdown_delay", "feed_portion"))
ENRICHMENT, YIELD, PEAK = 0.1975, 2.05, 2.0  # of the feed; neutrons per capture in uranium-235; worth in the middle over the mean, for a sine
NEVER, FAR = math.inf, 1300.0  # K, where a run is stopped
# rods from s, steam (start of the cut s, share left), more steam, fuel pumps, coolant pumps (stopped until s), blocked pipe
CASES = {
    "coolant_stops": {"coolant_until": NEVER},
    "coolant_stops_and_starts": {"coolant_until": 120.0},
    "fuel_pumps_stop": {"fuel": 0.0, "cut": (CUTBACK, LEFT)},
    "one_fuel_pump_stops": {"fuel": [0.0, 1.0, 1.0]},
    "steam_half_more": {"steam": 1.5},
    "module_blocked_fuel": {"blocked": "tubes_b"},
    "module_blocked_coolant": {"blocked": "shell_b"},
    "feed_of_a_day": {"feed": 1.0},
    "coolant_stops_rods": {"coolant_until": NEVER, "rods": SHUTDOWN},
    "steam_lost_rods": {"cut": (0.0, 0.0), "rods": SHUTDOWN},
}
# not among the cases of the targets: added when runs had shown that the coolant freezes and that one day of feed is too much
REMEDIES = {
    "coolant_stops_steam_cut": {"coolant_until": NEVER, "cut": (CUTBACK, LEFT)},
    "coolant_stops_steam_cut_rods": {"coolant_until": NEVER, "cut": (CUTBACK, LEFT), "rods": SHUTDOWN},
    "coolant_stops_steam_cut_5_s_rods": {"coolant_until": NEVER, "cut": (COOLANT_CUTBACK, LEFT), "rods": PUMP_SHUTDOWN},
    "fuel_pumps_stop_rods": {"fuel": 0.0, "cut": (CUTBACK, LEFT), "rods": PUMP_SHUTDOWN},
    "feed_of_half_a_day": {"feed": 0.5},
    "feed_of_a_quarter_day": {"feed": PORTION},
}
ALL = CASES | REMEDIES


def read(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def burnup() -> list[dict]:
    return read(HERE.parent / "minor_smr_burnup" / f"{BURNUP}.toml")["step"]


def salt_of(year: float, weak: bool, coarse: bool = COARSE) -> dict:
    """Kinetics of the plant with the salt of `year`; `weak`: both coefficients two standard errors up."""
    row = next(s for s in burnup() if s["year"] == year)
    found = {k: (row[k], row[f"{k}_sigma"]) for k in ("salt_coefficient", "total_coefficient")}
    for case in read(HERE.parent / "minor_smr_burnup" / "coefficients.toml")["case"]:
        if case["core"] == BURNUP and case["year"] == year and (year == 1 or not coarse):
            found = {k: tuple(case[k]) for k in found}
    salt, total = (mean + 2 * error * weak for mean, error in found.values())
    delayed = {c["year"]: c for c in read(HERE.parent / "minor_smr_plant" / "kinetics.toml")["case"]}[year if year in (0, 30) else 16.5]
    return {"salt_coefficient": salt, "graphite_coefficient": total - salt, "generation_time": delayed["generation_time"],
            "delayed_fractions": tuple(delayed["beta_born"]), "decay_constants": tuple(delayed["decay_constants"])}


def feed_worth(year: float) -> float:
    """Reactivity of one day of uranium feed, all of it in the middle of the core: the worst place."""
    steps = burnup()
    row = next(s for s in steps if s["year"] == year)
    feed = max(s["feed_rate"] for s in steps if s.get("feed_rate")) / 365.25
    built = build()
    core = built["fuel_volume"] - built["outside"]
    return row["loss_U235"] * feed * ENRICHMENT / row["u235"] * (YIELD / row["keff"] - 1) * built["fuel_volume"] / core * PEAK


def one(job: tuple, coarse: bool = COARSE, curve: list | None = None) -> dict:
    """What a run reaches; `curve` takes a row a step: s, MW, hottest fuel, hottest graphite, coldest coolant K."""
    name, year, weak, step = job
    case = ALL[name]
    thermal = integral_thermal(freezing=True, apart=int("blocked" in case))
    plant = integral_plant(thermal, salt_of(year, weak, coarse))
    if "blocked" in case:
        block(thermal.fuel if case["blocked"].startswith("tubes") else thermal.coolant, case["blocked"])
    fuel_cells, back = thermal.fuel.cells, thermal.fuel.cells["returns"].start
    shut = fuel_cells["tubes_b"] if "blocked" in case else slice(0, 0)
    open_cells = [i for i in range(thermal.fuel.size) if not shut.start <= i < shut.stop]
    added = feed_worth(year) * case.get("feed", 0.0)
    row = {"feed_pcm": 1e5 * added} if added else {}
    row |= {"fuel_high": 0.0, "graphite_high": 0.0, "power_high": 0.0, "wall_high": 0.0, "fuel_low": math.inf, "coolant_low": math.inf}
    begin = case.get("cut", (NEVER, 1.0))
    while plant.time < LAST:
        now = plant.time + step
        cut = 1 - (1 - begin[1]) * min(max(now - begin[0], 0) / FALL, 1)
        given = dict(inserted_reactivity=added + RODS * min(max(now - case.get("rods", NEVER), 0) / RODS_IN, 1), pump_drive=case.get("fuel", 1.0),
                   coolant_drive=1.0 if now > case.get("coolant_until", 0.0) else 0.0, sink_fraction=cut * case.get("steam", 1.0))
        try:
            plant.step(step, **given)
        except (ValueError, RuntimeError) as failure:
            row |= {"runs_away_at": plant.time, "why": str(failure).splitlines()[0]}
            break
        fields = {k: plant.fields[k].values for k in ("fuel_temperature", "graphite_temperature", "coolant_temperature", "power")}
        fuel = fields["fuel_temperature"]
        for key, value in (("fuel_high", fuel.max()), ("graphite_high", fields["graphite_temperature"].max()), ("power_high", fields["power"][0] / 1e6),
                           ("wall_high", fuel[back])):
            row[key] = max(row[key], float(value))
        row["fuel_low"] = min(row["fuel_low"], float(fuel[open_cells].min()))
        row["coolant_low"] = min(row["coolant_low"], float(fields["coolant_temperature"].min()))
        if curve is not None:
            curve.append([plant.time, fields["power"][0] / 1e6, fuel.max(), fields["graphite_temperature"].max(), fields["coolant_temperature"].min()])
        if fuel.max() > FAR:
            row["runs_away_at"] = plant.time
            break
    if "blocked" in case:
        row["blocked_module_low"] = float(fuel[shut].min())
    return row | {"fuel_end": float(fuel.max()), "graphite_end": float(fields["graphite_temperature"].max()), "power_end": float(fields["power"][0] / 1e6)}


def jobs(step: float = STEP) -> list[tuple]:
    return [(name, year, weak, step) for name in ALL for year in AGES for weak in (False, True)]


# name of the curve: run, coarse coefficients
CURVES = {
    "one_pump_coarse": (("one_fuel_pump_stops", 30, False, STEP), True), "one_pump_coarse_weak": (("one_fuel_pump_stops", 30, True, STEP), True),
    "one_pump_fine": (("one_fuel_pump_stops", 30, False, STEP), False), "one_pump_fine_weak": (("one_fuel_pump_stops", 30, True, STEP), False),
    "coolant_steam_on": (("coolant_stops_rods", 30, True, STEP), False), "coolant_cut_10_s": (("coolant_stops_steam_cut_rods", 30, True, STEP), False),
    "coolant_cut_5_s": (("coolant_stops_steam_cut_5_s_rods", 30, True, STEP), False),
    "pumps_no_rods": (("fuel_pumps_stop", 30, True, STEP), False), "pumps_rods": (("fuel_pumps_stop_rods", 30, True, STEP), False)}


def traced(name: str) -> np.ndarray:
    rows = []
    one(*CURVES[name], curve=rows)
    return np.array(rows, dtype=np.float32)


def main():
    if sys.argv[1:] == ["curves"]:
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as pool:
            np.savez_compressed(HERE / "old_salt_curves.npz", **dict(zip(CURVES, pool.map(traced, CURVES), strict=True)))
        return
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as pool:
        found = dict(zip(jobs(), pool.map(one, jobs(), chunksize=1), strict=True))
    for job, row in found.items():
        if "runs_away_at" in row:
            print(job, row)
    lines = ["# Written by old_salt.py. K, MW. Years of the salt; weak: temperature coefficients two standard errors up. *_high, *_low: within 600 s."]
    targets = {}
    for kind in (False, True):
        rows = {k: v for k, v in found.items() if k[2] == kind and k[0] in CASES}
        rods = [v["wall_high"] for k, v in rows.items() if "rods" in CASES[k[0]]]
        targets["weak" if kind else "nominal"] = {
            "O1": max(v["fuel_high"] for v in rows.values()) <= 1033, "O2": max(v["graphite_high"] for v in rows.values()) <= 1003,
            "O3": min(v["fuel_low"] for v in rows.values()) >= 717, "O4": min(v["coolant_low"] for v in rows.values()) >= 668, "O5": max(rods) <= 900}
    for name, row in targets.items():
        lines += [f"\n[targets.{name}]", *(f"{k} = {str(bool(v)).lower()}" for k, v in row.items())]
    for (name, year, weak, _), row in found.items():
        lines += ["\n[[run]]", f'case = "{name}"', f"year = {year}", f"weak = {str(weak).lower()}", *(f'{k} = "{v}"' if isinstance(v, str) else f"{k} = {v:.5g}" for k, v in row.items())]
    (HERE / f"old_salt{'_coarse' * COARSE}.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:16]))
    for name in ALL:
        for key in ("fuel_high", "graphite_high", "wall_high", "power_high", "fuel_low", "coolant_low", "power_end"):
            print(f"{name:26s} {key:14s}", *(f"{found[name, y, w, STEP][key]:7.1f}" for w in (False, True) for y in AGES))


if __name__ == "__main__":
    main()
