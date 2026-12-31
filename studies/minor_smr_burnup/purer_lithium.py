"""Thirty years with a fifth of the lithium-6 in the first load and in the salt that is replaced. Writes purer_lithium.toml.

    PYTHONPATH=. python studies/minor_smr_burnup/purer_lithium.py        OpenMC, about an hour with BURN_THREADS=3; finished steps are kept

Same core, salt and power as long_life_purge10_vessel2.toml. The enrichment of the first load is found first, from keff at
three values. Targets L1 to L4: docs/design/design-review.md, twenty-third round.
"""

import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from run import NAMES, SIZE, burn, write  # noqa: E402

BEFORE, NAME, LEFT, PURGE = "long_life_purge10_vessel2", "long_life_purge10_lithium", 0.2, 0.1
TRIED = (0.050, 0.054, 0.058)
FINER = SIZE | {"particles": 20000, "batches": 130}


def main():
    before = tomllib.loads((HERE / f"{BEFORE}.toml").read_text(encoding="utf-8"))
    design = {n: before["design"][n] for n in NAMES}
    rest = {"purge": PURGE, "outside": before["design"]["salt_outside"], "operation": {"outlet_temperature": before["design"]["outlet_temperature"]}}
    old = burn(f"{NAME}_as_before", design, years=(0,), size=FINER, warm=(), **rest)[0]  # the same start with more neutrons
    starts = [burn(f"{NAME}_start_{1e4 * x:.0f}", design | {"enrichment": x}, years=(0,), size=FINER, warm=(), lithium=LEFT, **rest)[0] for x in TRIED]
    line = np.polyfit([1 / s["keff"] for s in starts], TRIED, 2)
    design["enrichment"] = round(float(np.polyval(line, 1 / old["keff"])), 5)
    rows = burn(NAME, design, lithium=LEFT, **rest)
    write(NAME, design, rows, rest["outside"], rest["operation"])

    def over_time(steps, key):
        spans = np.diff([s["year"] for s in steps])
        return float(sum(span * s[key] for span, s in zip(spans, steps, strict=False)))

    was = before["step"]
    lines = ["# Written by purer_lithium.py. before: long_life_purge10_vessel2. kg, atoms, 1/K.", "\n[start]", f"keff_before = {old['keff']:.5f}", f"keff_before_error = {old['keff_sigma']:.5f}"]
    lines += [f"keff_{1e4 * x:.0f} = {s['keff']:.5f}" for x, s in zip(TRIED, starts, strict=True)]
    lines += [f"enrichment = {design['enrichment']}", f"u235 = {rows[0]['u235']:.5g}", f"u235_before = {was[0]['u235']:.5g}"]
    lines += ["\n[thirty_years]", f"last_year = {rows[-1]['year']:g}"]
    for name, steps in (("", rows), ("_before", was)):
        lines += [f"fed{name} = {over_time(steps, 'feed_rate'):.5g}", f"mean_lithium_6{name} = {over_time(steps, 'li6') / steps[-1]['year']:.5g}", f"first_lithium_6{name} = {steps[0]['li6']:.5g}",
                  f"plutonium_at_the_end{name} = {steps[-1]['plutonium']:.5g}", f"highest_coefficient_two_errors_up{name} = {max(s['total_coefficient'] + 2 * s['total_coefficient_sigma'] for s in steps if 'total_coefficient' in s):.4g}"]
    (HERE / "purer_lithium.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
