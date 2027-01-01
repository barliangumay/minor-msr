"""Discarded salt of 30 years: heat, fluorine, plutonium, and how long it stays harmful. Writes waste.toml.

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/waste.py          a minute; needs OpenMC for its decay chain

Targets V1 to V5: docs/design/design-review.md, twentieth round.
"""

import math
import os
import pickle
import tomllib
from pathlib import Path

import numpy as np
import openmc.data
import openmc.deplete
from openmc.deplete.cram import CRAM48
from scipy.optimize import brentq
from scipy.sparse import csc_matrix, lil_matrix

from minor.data.fission import ELECTRONVOLT
from minor.data.salt import load_salt
from minor.design.burnup import element, fuel_data, salt_volume
from minor.design.drain import fluorine_stays
from minor.design.integral import load_choices
from minor.design.waste import canister

HERE = Path(__file__).parent
BURNUP = "long_life_purge5_vessel3"
YEAR, AVOGADRO = 365.25 * 86400, 6.02214e23
PURGE, WAIT, END = load_choices()["fuel"]["purge"], 1.0, 30.0  # share a year; years in a tank; year of the last filling
WIDE, AIR, MIDDLE = 0.5, 313.15, 650.0  # m, K, K
COVERS = (0.03, 0.04, 0.06, 0.1, 0.15, 0.2)  # m of mineral wool
AGES = (0.0, 1, 2, 3, 5, 10, 20, 30, 50, 70, 100, 200, 300, 500, 1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6)  # years
SIGNIFICANT = 8.0  # kg of plutonium, IAEA
MEASURED = 0.01  # error of the plutonium in a sample and of the amount of salt, together
TAILS, NATURAL = 0.0025, 0.00711  # weight fractions of U-235
# Sv/Bq, swallowed by an adult, ICRP 72, from memory of the table; daughters that follow at once are added
SWALLOWED = {"Sr90": 3.07e-8, "Cs137": 1.3e-8, "Cs134": 1.9e-8, "Cs135": 2.0e-9, "Ce144": 5.2e-9, "Pm147": 2.6e-10, "Eu154": 2.0e-9, "Eu155": 3.2e-10, "Sm151": 9.8e-11,
             "Tc99": 6.4e-10, "I129": 1.1e-7, "Zr93": 1.1e-9, "Se79": 2.9e-9, "Sn126": 4.7e-9,
             "Ra226": 2.8e-7, "Pb210": 6.9e-7, "Po210": 1.2e-6, "Ra223": 1.0e-7, "Ra225": 9.9e-8, "Ac225": 2.4e-8, "Ac227": 1.1e-6, "Ra228": 6.9e-7, "Th228": 7.2e-8,
             "Th229": 4.9e-7, "Th230": 2.1e-7, "Th231": 3.4e-10, "Th232": 2.3e-7, "Th234": 3.4e-9, "Pa231": 7.1e-7, "Pa233": 8.7e-10,
             "U232": 3.3e-7, "U233": 5.1e-8, "U234": 4.9e-8, "U235": 4.7e-8, "U236": 4.7e-8, "U238": 4.5e-8, "Np237": 1.1e-7, "Np239": 8.0e-10,
             "Pu238": 2.3e-7, "Pu239": 2.5e-7, "Pu240": 2.5e-7, "Pu241": 4.8e-9, "Pu242": 2.4e-7, "Am241": 2.0e-7, "Am242_m1": 1.9e-7, "Am243": 2.0e-7,
             "Cm242": 1.2e-8, "Cm243": 1.5e-7, "Cm244": 1.2e-7, "Cm245": 2.1e-7, "Cm246": 2.1e-7}


class Decay:
    """The whole decay chain as a matrix; atoms are vectors in its order."""

    def __init__(self):
        self.chain = openmc.deplete.Chain.from_xml(os.environ["OPENMC_CHAIN_FILE"])
        self.index = {n.name: i for i, n in enumerate(self.chain.nuclides)}
        size = len(self.index)
        matrix, self.watts, self.rate = lil_matrix((size, size)), np.zeros(size), np.zeros(size)
        for i, nuclide in enumerate(self.chain.nuclides):
            if nuclide.half_life:
                self.rate[i] = math.log(2) / nuclide.half_life
                matrix[i, i] -= self.rate[i]
                self.watts[i] = self.rate[i] * nuclide.decay_energy * ELECTRONVOLT
                for mode in nuclide.decay_modes:
                    if mode.target in self.index:
                        matrix[self.index[mode.target], i] += self.rate[i] * mode.branching_ratio
        self.matrix = csc_matrix(matrix)
        self.harm = np.array([SWALLOWED.get(n, 0.0) for n in self.index]) * self.rate
        self.kilograms = np.array([openmc.data.atomic_mass(n) if n in openmc.data.ATOMIC_NUMBER else _mass(n) for n in self.index]) / AVOGADRO / 1e3

    def vector(self, atoms: dict) -> np.ndarray:
        return np.array([atoms.get(n, 0.0) for n in self.index])

    def after(self, atoms: np.ndarray, years: float) -> np.ndarray:
        return CRAM48(self.matrix, atoms, years * YEAR) if years else atoms

    def of(self, symbol: str) -> np.ndarray:
        return np.array([element(n) == symbol for n in self.index])


def _mass(name: str) -> float:
    return openmc.data.atomic_mass(name.split("_")[0])


def discarded(states: list, steps: list, decay: Decay) -> tuple[list, dict]:
    """(year, atoms) that leave in every piece of the 30 years, and kg of uranium fed."""
    data = fuel_data()
    molar, lithium = data["molar_volume"](911.0), (1 - data["feed_uranium_fraction"]) / data["feed_uranium_fraction"]
    per_kg = (molar["UF4"] + lithium * molar["LiF"]) * 1e-6 / 0.238  # m^3 of feed for a kg of uranium
    years = np.array([s["year"] for s in states], float)
    table = np.array([decay.vector(s["salt"]) for s in states])
    basis = salt_volume(states[0]["salt"], 911.0)
    out, fed = [], 0.0
    for row, later in zip(steps, steps[1:], strict=False):
        cuts = np.linspace(row["year"], later["year"], max(2, math.ceil(later["year"] - row["year"]) + 1))
        for a, b in zip(cuts, cuts[1:], strict=False):
            middle = (a + b) / 2
            i = min(np.searchsorted(years, middle) - 1, len(years) - 2)
            way = (middle - years[i]) / (years[i + 1] - years[i])
            share = (PURGE + row["feed_rate"] * per_kg / basis) * (b - a)
            out.append((middle, share * (table[i] * (1 - way) + table[i + 1] * way)))
        fed += row["feed_rate"] * (later["year"] - row["year"])
    return out, {"uranium_fed_kg": fed, "volume_m3": basis * sum(PURGE * (y1["year"] - y0["year"]) + y0["feed_rate"] * per_kg / basis * (y1["year"] - y0["year"]) for y0, y1 in zip(steps, steps[1:], strict=False)), "filling_m3": basis}


def main():
    decay, salt = Decay(), load_salt("msre_fuel")
    states = pickle.loads((HERE.parent / "minor_smr_burnup" / "work" / f"{BURNUP}.pickle").read_bytes())[1]
    found = tomllib.loads((HERE.parent / "minor_smr_burnup" / f"{BURNUP}.toml").read_text(encoding="utf-8"))
    steps = found["step"]
    pieces, amounts = discarded(states, steps, decay)
    last = decay.vector(states[-1]["salt"])
    out = {"amounts": amounts | {"last_filling_and_discarded_m3": amounts["volume_m3"] + amounts["filling_m3"]}}

    # one canister of the last salt
    volume, moles = amounts["filling_m3"], sum(states[-1]["salt"].get(n, 0.0) for n in states[-1]["salt"] if element(n) in ("Li", "Be", "Zr", "U")) / AVOGADRO
    rows = {}
    for age in AGES[:11]:
        watts = float(decay.watts @ decay.after(last, age))
        row = canister(watts / volume, WIDE, AIR, salt.liquidus)
        rows[f"age_{age:g}"] = {"watts_per_m3": watts / volume, "wall": row["wall"], "middle": row["middle"], "fluorine_stays_above": fluorine_stays(2 * watts / moles)}
    out["canister"] = rows
    held = lambda age: rows_at(decay, last, volume, moles, salt, age)  # noqa: E731
    out["fluorine"] = {"years_wall_above": brentq(held, 0.0, 300.0) if held(0.0) > 0 > held(300.0) else (0.0 if held(0.0) <= 0 else math.inf)}
    widest = brentq(lambda d: canister(rows["age_1"]["watts_per_m3"], d, AIR, salt.liquidus)["middle"] - MIDDLE, 0.05, 5.0)
    out["fluorine"]["widest_canister_for_650_K"] = widest
    covered = {}
    for cover in COVERS:
        states_of = {age: canister(rows[f"age_{age:g}"]["watts_per_m3"], WIDE, AIR, salt.liquidus, cover=cover) for age in AGES[1:11]}
        warm = [age for age, row in states_of.items() if row["wall"] >= rows[f"age_{age:g}"]["fluorine_stays_above"]]
        solid = [age for age, row in states_of.items() if row["middle"] <= MIDDLE]
        covered[f"cover_{1e3 * cover:g}_mm"] = {"solid_from_age": min(solid, default=math.inf), "warm_enough_until_age": max(warm, default=0.0),
                                               **{f"{k}_at_age_{a:g}": states_of[a][k] for a in (1, 10, 100) for k in ("wall", "middle")}}
    out["wool"] = covered

    # everything, one year after the end and later
    store = sum(decay.after(atoms, END + 1 - year) for year, atoms in pieces) + decay.after(last, 1.0)
    fed = amounts["uranium_fed_kg"]
    start = {n: states[0]["salt"][n] / AVOGADRO * openmc.data.atomic_mass(n) / 1e3 for n in ("U235", "U238")}
    carrier = 0.0  # the carrier melt of the purge brings no uranium
    light = fed * fuel_data()["feed_enrichment"] + start["U235"] + carrier
    ore = (light - TAILS * (fed + sum(start.values()))) / (NATURAL - TAILS)  # kg of natural uranium
    # with all daughters in balance: U-238 and U-235 series, each daughter as active as its parent
    active = {n: ore * share * 1e3 / openmc.data.atomic_mass(n) * AVOGADRO * math.log(2) / openmc.data.half_life(n) for n, share in (("U238", 1 - NATURAL), ("U235", NATURAL))}
    harm_ore = active["U238"] * sum(SWALLOWED[n] for n in ("U238", "Th234", "U234", "Th230", "Ra226", "Pb210", "Po210")) + active["U235"] * sum(SWALLOWED[n] for n in ("U235", "Pa231", "Ac227", "Ra223"))
    times, heat, harm = np.array(AGES), [], []
    for age in AGES:
        now = decay.after(store, age)
        heat.append(float(decay.watts @ now))
        harm.append(float(decay.harm @ now))
    over = np.log(np.array(harm) / harm_ore)
    crossing = [math.exp(np.interp(0, [over[i + 1], over[i]], [math.log(times[i + 1]), math.log(times[i])])) for i in range(1, len(over) - 1) if over[i] > 0 >= over[i + 1]]
    first = decay.after(store, 0.0)
    out["store"] = {"heat_W": heat[0], "heat_after_10_years_W": heat[AGES.index(10)], "heat_after_100_years_W": heat[AGES.index(100)], "natural_uranium_t": ore / 1e3,
                    "harm_over_ore_at_first": harm[0] / harm_ore, "years_until_as_ore": crossing[-1] if crossing else math.inf}
    top = np.argsort(-decay.harm * decay.after(store, 1e4))[:4]
    names = list(decay.index)
    out["harm_over_ore"] = {f"after_{t:g}_years": h / harm_ore for t, h in zip(AGES, harm, strict=True)}
    whole = {s: float(decay.kilograms[decay.of(s)] @ first[decay.of(s)]) for s in ("U", "Np", "Pu", "Am", "Cm")}
    out["store_kg"] = whole | {f"{n}": float(decay.kilograms[decay.index[n]] * first[decay.index[n]]) for n in ("U235", "Pu238", "Pu239", "Pu240", "Pu241", "Pu242")}
    worst = [names[i] for i in top]

    # plutonium: in the reactor, and leaving in a year
    rows = {}
    pu = decay.of("Pu")
    for state, step in zip(states, steps, strict=True):
        if state["year"] in (1, 5.5, 10, 20, 30):
            kg = float(decay.kilograms[pu] @ decay.vector(state["salt"])[pu])
            rows[f"year_{state['year']:g}"] = {"in_the_salt_kg": kg, "file_kg": step["plutonium"], "error_kg": MEASURED * kg, "leaves_a_year_kg": PURGE * kg, "smallest_loss_seen_kg": 3.3 * MEASURED * kg * math.sqrt(2)}
    out["plutonium"] = rows
    out["plutonium"]["error_allowed_kg"] = SIGNIFICANT / 3.3
    out["plutonium"]["measured_within_percent"] = 100 * SIGNIFICANT / 3.3 / max(r["in_the_salt_kg"] for r in rows.values() if isinstance(r, dict))

    lines = ["# Written by waste.py. K, W, m, m^3, kg, years.", f"harmful_after_10_000_years = {worst}".replace("'", '"')]
    for name, table in out.items():
        flat = {k: v for k, v in table.items() if not isinstance(v, dict)}
        lines += [f"\n[{name}]", *(f'"{k}" = {v:.5g}' for k, v in flat.items())]
        for k, v in table.items():
            if isinstance(v, dict):
                lines += [f'\n[{name}."{k}"]', *(f"{a} = {b:.5g}" for a, b in v.items())]
    (HERE / "waste.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def rows_at(decay, atoms, volume, moles, salt, age) -> float:
    """K by which the wall of a canister stands over the temperature that keeps fluorine in the salt."""
    watts = float(decay.watts @ decay.after(atoms, age))
    return canister(watts / volume, WIDE, AIR, salt.liquidus)["wall"] - fluorine_stays(2 * watts / moles)


if __name__ == "__main__":
    main()
