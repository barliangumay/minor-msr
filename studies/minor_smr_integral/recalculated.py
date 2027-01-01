"""The whole chain with the groove and the purer lithium against its targets and against the results before. Writes recalculated.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/recalculated.py          a second

Order of the runs before it: minor_smr_burnup/run.py --purge 0.1 --vessel --tag 3 long_life, coefficients.py, then here rods.py, rods.py --judge,
start_up.py, leak_keff.py, leak_restart.py, second_shutdown.py, tank.py --burnt, old_salt.py, uncertain.py, tritium.py, load_following.py,
pumps_follow.py, load_wall.py, waste.py, later.py. The results of the layout before are in before_groove/. Targets Z1 to Z7:
docs/design/design-review.md, thirty-third round.
"""

import tomllib
from pathlib import Path

HERE = Path(__file__).parent
STUDY = HERE.parent / "minor_smr_burnup"
BEFORE, LITHIUM, NOW = (f"long_life_purge10_{n}" for n in ("vessel2", "lithium", "vessel3"))
AGES = (0, 1, 5.5, 16.5, 30)


def read(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def both(name: str) -> tuple[dict, dict]:
    """Results of a study before and now."""
    return read(HERE / "before_groove" / f"{name}.toml"), read(HERE / f"{name}.toml")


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
    shut = [{y: s["keff"][f"rest_15_kg_{y}"] for y in (0, 1, 30)} for s in second]
    steam = {float(k.removeprefix("year_")): v["steam_ratio_400"] for k, v in flat(tritium[1]["purer"]).items()}
    hole = [r["hole"]["all"] for r in rods]
    met = {
        "Z1": burnt[NOW]["last_year"] == 30 and burnt[NOW]["fed"] <= 1.03 * burnt[LITHIUM]["fed"],
        "Z2": all(c["finer"] and sum(c["total_coefficient"]) + c["total_coefficient"][1] < 0 for c in slopes[NOW].values()),
        "Z3_L1": hole[1]["least_below_critical"] >= 1000, "Z3_L2": hole[1]["guides_cost_mean"] <= 500, "Z3_L3": hole[1]["fall_s"] <= 20, "Z3_L4": hole[1]["L4"], "Z3_L5": hole[1]["L5"],
        "Z4": all(k + 3 * s <= 0.995 for k, s in shut[1].values()) and second[1]["line"]["seconds"] <= 60 and second[1]["line"]["bf3_pressure"] <= 40e3,
        "Z5_ages": not ruled[1]["ran_away"] and within(ruled[1]), "Z5_uncertain": within(spread[1]), "Z5_wall": ruled[1]["wall_high"] <= 900 and spread[1]["wall_high"] <= 900, "Z6": in_tank[1] < 0.95, "Z7": max(v for y, v in steam.items() if y > 0.25) <= 10}
    lines = ["# Written by recalculated.py. before: long_life_purge10_vessel2; lithium: the purer lithium alone; now: with the groove too. K, kg, pcm, pcm/K."]
    lines += ["\n[targets]", *(f"{k} = {str(bool(v)).lower()}" for k, v in met.items())]
    for name, key in ((BEFORE, "before"), (LITHIUM, "lithium"), (NOW, "now")):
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
    (HERE / "recalculated.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def within(row: dict) -> bool:
    return row["fuel_high"] <= 1033 and row["graphite_high"] <= 1003 and row["fuel_low"] >= 717 and row["coolant_low"] >= 668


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
