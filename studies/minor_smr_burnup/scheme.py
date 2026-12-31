"""What the time steps alone do to the salt of check.py. Writes scheme.toml.

    PYTHONPATH=. python studies/minor_smr_burnup/scheme.py

No transport: the cross sections that run.py kept in work/ are used, drawn straight from one step to
the next. The first two years of the compact core with its feed are solved three ways: with the
steps of run.py, with the same steps in the scheme of check.py (constant extrapolation, constant
midpoint), and with 40 and 80 parts per step, extrapolated to infinitely many. Atoms are given over
those of the last. Needs OPENMC_CHAIN_FILE.
"""

import pickle
from pathlib import Path

from minor.design.burnup import (
    AVOGADRO,
    FEED_ISOTOPE,
    GASES,
    METALS,
    fuel_data,
    keff,
    salt_volume,
)
from minor.design.smr import load_limits
from minor.species.depletion import REACTIONS, deplete, element
from minor.species.msre_depletion import load_chain

HERE = Path(__file__).parent
YEAR = 365.25 * 86400
SHOWN = ("U235", "U238", "Pu239", "Pu241", "Sm149", "Cs137")
UNTIL, PARTS = 2.0, 40


def main():
    rows, runs = pickle.loads((HERE / "work" / "compact.pickle").read_bytes())
    chain, limits, data = load_chain(), load_limits(), fuel_data()
    power = limits["thermal_power"] * limits["capacity_factor"]
    molar, share = data["molar_volume"](911.0), data["feed_uranium_fraction"]
    lithium = 1 / share - 1
    added = (molar["UF4"] + lithium * molar["LiF"]) * 1e-6 / AVOGADRO
    light = data["feed_enrichment"]
    light /= light + (1 - light) * FEED_ISOTOPE
    leaving = {n: 1 / data["gas_removal_time"] for n in GASES}
    leaving |= {n: 1 / data["metal_removal_time"] for n in METALS}

    def heat(salt, micro):
        return sum(salt.get(n, 0.0) * micro.get((n, "fission"), 0.0) * q
                   for n, q in chain.fission_q.items())

    def between(i, x, salt):
        """Cross sections a share `x` of step `i` after its start."""
        a, b = (r["rates"].micro(r["rates"].ratio(salt)) for r in runs[i:i + 2])
        return {n: (1 - x) * a.get(n, 0.0) + x * b.get(n, 0.0) for n in a.keys() | b.keys()}

    def with_lithium(i, x, salt):
        """Li-6 is not in the chain's reactions; it is taken from run.py in every case."""
        a, b = (r["salt"]["Li6"] for r in runs[i:i + 2])
        return salt | {"Li6": a ** (1 - x) * b**x}

    def burn(i, salt, micro, watts, seconds):
        feed = rows[i]["feed_rate"] / 0.238 / YEAR * AVOGADRO
        bleed = feed * added / salt_volume(runs[i]["salt"], 911.0)
        inflow = {"U235": feed * light, "U238": feed * (1 - light), "Li7": feed * lithium,
                  "F19": feed * (4 + lithium)} if feed else {}
        out = {e: bleed + leaving.get(e, 0.0) for e in map(element, chain.names)}
        return deplete(chain, {n: v for n, v in micro.items() if n[1] in REACTIONS}, salt, watts,
                       seconds, feed=inflow, removal=out)

    def midpoint(i, salt, seconds):
        half = burn(i, salt, between(i, 0.0, salt), power, seconds / 2).salt
        half = with_lithium(i, 0.5, half)
        micro = between(i, 0.5, half)
        return burn(i, salt, micro, power * heat(salt, micro) / heat(half, micro), seconds)

    def fine(i, salt, seconds, parts):
        fissions = 0.0
        for j in range(parts):
            salt = with_lithium(i, j / parts, salt)
            done = burn(i, salt, between(i, (j + 0.5) / parts, salt), power, seconds / parts)
            salt, fissions = done.salt, fissions + done.fissions
        return salt, fissions

    lines = ["# Written by scheme.py: atoms over those with infinitely short steps, and the change of",
             "# keff in pcm that all differences in the salt together make."]
    start = runs[0]["salt"]
    coarse, some, more = start, start, start
    for i in range(next(i for i, r in enumerate(rows) if r["year"] >= UNTIL)):
        seconds = (rows[i + 1]["year"] - rows[i]["year"]) * YEAR
        done = midpoint(i, coarse, seconds)
        some, few = fine(i, some, seconds, PARTS)
        more, many = fine(i, more, seconds, 2 * PARTS)
        coarse, some, more = (with_lithium(i, 1.0, s) for s in (done.salt, some, more))
        exact = {n: max(2 * v - some.get(n, 0.0), 0.0) for n, v in more.items()}
        rates = runs[i + 1]["rates"]
        lines += ["\n[[step]]", f"year = {rows[i + 1]['year']}",
                  f"midpoint_fissions = {done.fissions / (2 * many - few):.4f}"]
        for name, salt in (("run", runs[i + 1]["salt"]), ("midpoint", coarse)):
            lines.append(f"{name}_keff_pcm = {1e5 * (keff(salt, rates) - keff(exact, rates)):.0f}")
            lines += [f"{name}_{n} = {salt[n] / exact[n]:.4f}" for n in SHOWN]
    (HERE / "scheme.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
