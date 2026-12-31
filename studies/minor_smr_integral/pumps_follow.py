"""Fuel pumps that slow down with the steam. Writes pumps_follow.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/pumps_follow.py

Runs of load_following.py at 5 % a minute, with the speed of the fuel pumps at 1 - share * (1 - steam). About seven minutes on
WORKERS processes, five if not set. Targets P1 to P3: docs/design/design-review.md, twenty-fourth round.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from load_following import one

HERE = Path(__file__).parent
SHARES, YEARS, KINDS, SPEED = (0.0, 0.4, 0.6, 0.8, 1.0), (1, 30), (1, -1), 5.0


def main():
    jobs = [(y, k, SPEED, s) for s in SHARES for y in YEARS for k in KINDS]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "5"))) as pool:
        found = list(pool.map(one, jobs))
    lines = ["# Written by pumps_follow.py. K; power over full power. share: part of the change of the steam that the fuel pumps follow. Worst of years 1 and 30, weak and strong feedback."]
    for share in SHARES:
        rows = [r for j, r in zip(jobs, found, strict=True) if j[3] == share]
        lines += [f"\n[share_{100 * share:g}]", f"wall_moves = {max(r['wall_high'] - r['wall_low'] for r in rows):.4g}",
                  f"power_minus_steam_after_ten_minutes = {max(max(abs(r['power_settled_low'] - 0.5), abs(r['power_settled_full'] - 1)) for r in rows):.3g}"]
        lines += [f"{k} = {(max if k.endswith('high') else min)(r[k] for r in rows):.5g}" for k in ("fuel_high", "graphite_high", "fuel_low", "coolant_low", "coolant_high", "power_high")]
        lines += [f"{k} = {sum(r[k] for r in rows) / len(rows):.5g}" for k in ("outlet_end_of_hold", "inlet_end_of_hold", "generators_end_of_hold")]
    (HERE / "pumps_follow.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
