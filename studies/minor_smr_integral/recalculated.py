"""The whole chain with 5 % of the salt replaced a year against its targets and against the results with 10 %. Writes recalculated.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/recalculated.py [--groove]          a second

`--groove`: the chain of round 33 instead, with the groove and the purer lithium against the layout before; writes purge10/recalculated.toml.
Order of the runs before it: minor_smr_burnup/run.py --purge 0.05 --vessel --tag 3 long_life, coefficients.py, then here rods.py, rods.py --judge,
start_up.py, leak_keff.py, leak_restart.py, second_shutdown.py, tank.py --burnt, old_salt.py, uncertain.py (also --ages), tritium.py,
load_following.py, pumps_follow.py, load_wall.py, vessel_wall.py, waste.py, later.py, corrosion_study.py, xenon_time.py, third_round.py.
Targets Z1 to Z7: docs/design/design-review.md, thirty-third round; Q1 to Q9: thirty-eighth round.
"""

import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).parent
STUDY = HERE.parent / "minor_smr_burnup"
GROOVE = sys.argv[1:] == ["--groove"]
# burnups before, to compare the uranium with, and now; folders of the results before and now
BEFORE, LITHIUM, NOW = ("long_life_purge10_vessel2", "long_life_purge10_lithium", "long_life_purge10_vessel3") if GROOVE else ("long_life_purge10_vessel3", "long_life_purge10_vessel3", "long_life_purge5_vessel3")
OLD, NEW = (HERE / "before_groove", HERE / "purge10") if GROOVE else (HERE / "purge10", HERE)
LIMITS = {"fuel_high": 1033, "graphite_high": 1003, "fuel_low": 717, "coolant_low": 668}  # K
AGES = (0, 1, 5.5, 16.5, 30)


def read(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def both(name: str) -> tuple[dict, dict]:
    """Results of a study before and now."""
    return read(OLD / f"{name}.toml"), read(NEW / f"{name}.toml")


def burnup(name: str) -> dict[str, float]:
    found = read(STUDY / f"{name}.toml")
    steps = found["step"]
    last, spans = steps[-1], [b["year"] - a["year"] for a, b in zip(steps, steps[1:], strict=False)]
    return {"salt_outside": found["design"]["salt_outside"], "last_year": last["year"], "keff_end": last["keff"], "keff_end_error": last["keff_sigma"], "keff_aim": last["keff_aim"],
            "keff_least": min(s["keff"] for s in steps), "u235_first": steps[0]["u235"], "fed": sum(t * s["feed_rate"] for t, s in zip(spans, steps, strict=False)),
            "uranium_end": last["uranium"], "plutonium_end": last["plutonium"], "conversion_start": steps[0]["conversion_ratio"], "conversion_end": last["conversion_ratio"]}


def coefficients(name: str) -> dict[float, dict]:
    """The finer runs, else those of the burnup run; pcm/K and standard error."""
    rows = {s["year"]: s for s in read(STUDY / f"{name}.toml")["step"] if "total_coefficient" in s}
    out = {y: {k: [1e5 * r[k], 1e5 * r[f"{k}_sigma"]] for k in ("salt_coefficient", "total_coefficient")} | {"finer": False} for y, r in rows.items()}
    for c in read(STUDY / "coefficients.toml")["case"]:
        if c["core"] == name:
            out[c["year"]] = {k: [1e5 * x for x in c[k]] for k in ("salt_coefficient", "total_coefficient")} | {"finer": True}
    return out


def with_rules(runs: list[dict]) -> dict[str, float]:
    """Worst of the events with the rules of operation, every age, weak and mean coefficients."""
    kept = ("coolant_stops_steam_cut_5_s_rods", "fuel_pumps_stop_rods", "one_fuel_pump_stops", "feed_of_a_quarter_day", "steam_half_more", "steam_lost_rods")
    rows = [r for r in runs if r["case"] in kept]
    return {"runs": len(rows), "ran_away": sum("runs_away_at" in r for r in rows)} | {k: max(r[k] for r in rows) for k in ("fuel_high", "graphite_high", "wall_high")} | {
        k: min(r[k] for r in rows) for k in ("fuel_low", "coolant_low")}


def main():
    burnt = {n: burnup(n) for n in (BEFORE, LITHIUM, NOW)}
    slopes = {n: coefficients(n) for n in (BEFORE, NOW)}
    rods, start, second, leak, uncertain, tank, tritium = (both(n) for n in ("rods", "start_up", "second_shutdown", "leak_keff", "uncertain", "tank_burnt", "tritium"))
    ruled = [with_rules(f["run"]) for f in both("old_salt")]
    spread = [{k: (max if k.endswith("high") else min)(row[k]["bound"] for row in u.values()) for k in ("fuel_high", "graphite_high", "wall_high", "fuel_low", "coolant_low")} for u in uncertain]
    in_tank = [max(r[k] + 3 * r[f"{k}_sigma"] for r in t["year"] for k in ("keff", "keff_cold")) for t in tank]
    mass = 15.0 if GROOVE else read(HERE.parents[1] / "minor" / "data" / "minor_smr_integral.toml")["second_shutdown"]["salt"]["value"]
    shut = [v for k, v in second[1]["keff"].items() if k.startswith(f"rest_{mass:g}_kg_")]  # every age, and the second burnup
    run_in = second[1]["line"].get(f"kg_{mass:g}", second[1]["line"])  # one mass only before round 39
    steam = {float(k.removeprefix("year_")): v["steam_ratio_400"] for k, v in flat(tritium[1]["purer"]).items()}
    hole = [r["hole"]["all"] for r in rods]
    met = {
        "Z1": burnt[NOW]["last_year"] == 30 and burnt[NOW]["fed"] <= 1.03 * burnt[LITHIUM]["fed"],
        "Z2": all(c["finer"] and sum(c["total_coefficient"]) + c["total_coefficient"][1] < 0 for c in slopes[NOW].values()),
        "Z3_L1": hole[1]["least_below_critical"] >= 1000, "Z3_L2": hole[1]["guides_cost_mean"] <= 500, "Z3_L3": hole[1]["fall_s"] <= 20, "Z3_L4": hole[1]["L4"], "Z3_L5": hole[1]["L5"],
        "Z4": all(k + 3 * s <= 0.995 for k, s in shut) and run_in["seconds"] <= 60 and run_in["bf3_pressure"] <= 40e3,
        "Z5_ages": not ruled[1]["ran_away"] and within(ruled[1]), "Z5_uncertain": within(spread[1]), "Z5_wall": ruled[1]["wall_high"] <= 900 and spread[1]["wall_high"] <= 900, "Z6": in_tank[1] < 0.95, "Z7": max(v for y, v in steam.items() if y > 0.25) <= 10}
    if not GROOVE:
        met |= purge_targets(met, in_tank[1])
    lines = ["# Written by recalculated.py. before: long_life_purge10_vessel2; lithium: the purer lithium alone; now: with the groove too. K, kg, pcm, pcm/K." if GROOVE else
             "# Written by recalculated.py. before: 10 % of the salt replaced a year; now: 5 %. Z: targets of round 33, Q: of round 38. K, kg, pcm, pcm/K."]
    lines += ["\n[targets]", *(f"{k} = {str(bool(v)).lower()}" for k, v in met.items())]
    for name, key in ((BEFORE, "before"), *([(LITHIUM, "lithium")] if GROOVE else []), (NOW, "now")):
        lines += [f"\n[burnup.{key}]", *(f"{k} = {v:.6g}" for k, v in burnt[name].items())]
    for name, key in ((BEFORE, "before"), (NOW, "now")):
        lines += [f"\n[coefficients.{key}]  # salt, its error, salt and graphite, its error", *(f'"{y:g}" = [{", ".join(f"{x:.3g}" for x in c["salt_coefficient"] + c["total_coefficient"])}]' for y, c in sorted(slopes[name].items()))]
    for i, key in enumerate(("before", "now")):
        lines += [f"\n[rods.{key}]", *(f"{k} = {v:.5g}" for k, v in hole[i].items() if not isinstance(v, bool)),
                  *(f'"below_critical_{y:g}" = {flat(rods[i]["hole"])[f"year_{y:g}"]["below_critical"]:.5g}' for y in AGES),
                  *(f'"allowed_{k}" = {v:.4g}' for k, v in rods[i]["allowed_in_operation"].items())]
        lines += [f"\n[second_shutdown.{key}]", *(f"{k} = {v}" for k, v in second[i]["keff"].items())]
        lines += [f"\n[transients.{key}]", *(f"{k} = {v:.5g}" for k, v in ruled[i].items())]
        lines += [f"\n[uncertain.{key}]", *(f"{k} = {v:.5g}" for k, v in spread[i].items())]
        lines += [f"\n[tank.{key}]", f"keff_three_errors_up = {in_tank[i]:.4g}"]
        lines += [f"\n[leak.{key}]  # pcm that coolant salt takes from the core", *(f"{n} = {1e5 * (1 / leak[i][n][0] - 1 / leak[i]['boron_0_' + n.rsplit('_', 1)[1]][0]):.0f}" for n in leak[i] if not n.startswith("boron_0_"))]
    (NEW / "recalculated.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def within(row: dict) -> bool:
    return all(row[k] <= limit if k.endswith("high") else row[k] >= limit for k, limit in LIMITS.items())


def purge_targets(met: dict, in_tank: float) -> dict[str, bool]:
    """Q1 to Q9 of round 38."""
    rods, later, waste, salt, chemistry = (read(HERE / f"{n}.toml") for n in ("rods", "later", "waste", "third_round", "corrosion_study"))
    ages = read(HERE / "uncertain_ages.toml")
    drawn = [row for event in ages.values() for row in event.values()]
    return {"Q1": met["Z3_L1"] and met["Z3_L2"] and met["Z3_L3"] and rods["hole"]["all"]["L5_by_the_rules"],
            "Q2": met["Z4"], "Q3": met["Z5_ages"] and met["Z5_uncertain"] and all(not row["ran_away"] and within({k: row[k]["bound"] for k in LIMITS}) for row in drawn), "Q4": in_tank < 0.95, "Q5": met["Z7"],
            "Q6": salt["graphite_mean"] <= 1013.2 and salt["graphite_worst_year"] <= salt["graphite_limit"],
            "Q7": all(r["graphite_peak"] <= 1023 and r["wall_peak"] <= 978 for n, r in later.items() if n.startswith("no_drain")),
            "Q8": waste["amounts"]["last_filling_and_discarded_m3"] <= 100 and waste["store"]["heat_W"] <= 100e3,
            "Q9": all(chemistry[f]["days_from_2_to_0.2_percent_year_30"] >= 7 and chemistry[f]["beryllium_kg_a_year"] <= 10 for f in ("U235", "Pu239")) and chemistry["chromium_outlet"]["gradient_scaled_from_the_msre"] <= 0.089e-3}


def flat(table: dict) -> dict[str, dict]:
    """Tables of years whose names have a dot in them, which TOML splits: year_5 with 5 inside becomes year_5.5."""
    out = {}
    for name, row in table.items():
        if not isinstance(row, dict):
            continue
        inner = {k: v for k, v in row.items() if isinstance(v, dict)}
        if len(inner) < len(row):
            out[name] = {k: v for k, v in row.items() if not isinstance(v, dict)}
        out |= {f"{name}.{k}": v for k, v in inner.items()}
    return out


if __name__ == "__main__":
    main()
