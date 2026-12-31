"""How long feed alone could still have held keff after the last run. Writes stop.toml.

    PYTHONPATH=. uv run python studies/minor_smr_burnup/stop.py

run.py ends a core when no feed reaches the aim at the end of the next whole step. This asks the same
balance for shorter steps, with and without the correction for what the last run missed. No transport.
Needs the work folder of run.py; a minute.
"""

import pickle
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
YEAR = 365.25 * 86400
NEXT = {"compact": 4, "balanced": 10}  # year at which the next run would have been


def one(name: str, corrected: bool) -> list[str]:
    from minor.design.burnup import NoFeed, advance, expected_miss
    from minor.design.smr import load_limits
    from minor.species.msre_depletion import load_chain

    limits, chain = load_limits(), load_chain()
    power = limits["thermal_power"] * limits["capacity_factor"]
    rows, runs = pickle.loads((HERE / "work" / f"{name}.pickle").read_bytes())
    last, before, whole = rows[-1]["year"], rows[-2]["year"], NEXT[name] - rows[-1]["year"]

    def missing(span):
        """The message if no feed holds keff that long."""
        miss = expected_miss(rows[-1]["keff"], runs[-2]["model"], span, last - before)
        try:
            advance(chain, runs[-1]["salt"], runs[-1]["rates"], power, span * YEAR,
                    rows[-1]["keff_aim"] - (miss if corrected else 0.0))
        except NoFeed as error:
            return str(error)
        return ""

    highest = float(re.search(r"highest is ([\d.]+)", missing(whole))[1])
    low, high = 0.0, whole
    while high - low > 0.06:
        middle = (low + high) / 2
        low, high = (low, middle) if missing(middle) else (middle, high)
    return ["\n[[case]]", f'core = "{name}"', f"corrected = {str(corrected).lower()}",
            f"last_run = {last}", f"aim = {rows[-1]['keff_aim']:.5g}",
            f"highest_keff_at_{NEXT[name]}_years = {highest}", f"years_more = {(low + high) / 2:.2g}"]


def main():
    jobs = [(n, c) for n in NEXT for c in (False, True)]
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(one, *zip(*jobs, strict=True)))
    text = "\n".join(["# Written by stop.py.", *(line for case in found for line in case)]) + "\n"
    (HERE / "stop.toml").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
