"""Fuel salt of a MINOR-SMR core while it burns, fed on line and never processed.

A melt of LiF and UF4 is added just fast enough to hold keff. It pushes as much of the mixed salt
out to storage, so the salt keeps its volume and everything dissolved in it is thinned. Noble gases
and metals leave on their own. One call of `advance` is one step between two transport runs, with
one-group cross sections that stay the same within it.
"""

import tomllib
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from minor.data.reactor import check_source, number
from minor.species.depletion import REACTIONS, Chain, deplete, element

BARN = 1e-28  # m^2
CUT = 0.63096  # eV, between the thermal and the epithermal flux; a bound of the CCFE-709 groups
AVOGADRO = 6.02214076e23
GASES = ("Kr", "Xe")
# ORNL/TM-7207 table 8, and Se and Te of ORNL-4541 table 3.7
METALS = ("Zn", "Ga", "Ge", "As", "Se", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
          "Sn", "Sb", "Te")
TRIVALENT = ("Y", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er",
             "Np", "Pu", "Am", "Cm")
ZIRCONIUM = {"Zr90": 0.5145, "Zr91": 0.1122, "Zr92": 0.1715, "Zr94": 0.1738, "Zr96": 0.0280}
MOLAR_MASS = {"Li6": 6.0151, "Li7": 7.0160, "Be9": 9.0122, "F19": 18.9984, "Zr": 91.224,
              "U235": 235.0439, "U238": 238.0508}  # g/mol
FEED_ISOTOPE = MOLAR_MASS["U235"] / MOLAR_MASS["U238"]
CATION = {"LiF": "Li", "BeF2": "Be", "ZrF4": "Zr", "UF4": "U"}
# neutrons a reaction takes away; fission makes its own
TAKES = {"(n,2n)": -1, "(n,3n)": -2, "(n,4n)": -3}
TOLERANCE = 1e-5  # of keff and of the energy of a step
MOST_FEED = 0.5  # largest share of the salt that one step may replace


@lru_cache(maxsize=1)
def fuel_data() -> dict:
    """Values of data/minor_smr_fuel.toml; `molar_volume` is a function of temperature, cm^3."""
    data = tomllib.loads((files("minor.data") / "minor_smr_fuel.toml").read_text(encoding="utf-8"))
    for name, entry in data["quantities"].items():
        check_source(entry, data["sources"], name)
    out = {n: number(q["value"], n) for n, q in data["quantities"].items()}
    volumes = dict(data["molar_volume"])
    check_source({"uncertainty": "not_reported", "source": volumes.pop("source")},
                 data["sources"], "molar_volume")
    (t0, t1) = volumes.pop("temperatures")

    def molar_volume(temperature: float) -> dict:
        share = (temperature - t0) / (t1 - t0)
        return {n: a + share * (b - a) for n, (a, b) in volumes.items()}

    return out | {"molar_volume": molar_volume}


def start_salt(spec: dict, volume: float) -> dict:
    """Atoms in `volume` (m^3) of the salt of an OpenMC specification with U-235 and U-238 only."""
    from minor.adapters.openmc_msre import salt_weight_percent

    percent = salt_weight_percent(spec)
    grams = spec["salt"]["density"] * 1e6 * volume / 100  # per weight percent
    li7 = spec["salt"]["li7_atom_fraction"]
    lithium = (1 - li7) * MOLAR_MASS["Li6"] + li7 * MOLAR_MASS["Li7"]
    moles = {
        "Li6": percent["Li"] / lithium * (1 - li7), "Li7": percent["Li"] / lithium * li7,
        "Be9": percent["Be"] / MOLAR_MASS["Be9"], "F19": percent["F"] / MOLAR_MASS["F19"],
        "U235": percent["U235"] / MOLAR_MASS["U235"], "U238": percent["U238"] / MOLAR_MASS["U238"],
    }
    moles |= {n: percent["Zr"] / MOLAR_MASS["Zr"] * share for n, share in ZIRCONIUM.items()}
    return {n: m * grams * AVOGADRO for n, m in moles.items()}


def carrier_of(salt: dict, temperature: float = 911.0) -> dict:
    """The fresh salt without its UF4, as much as fills the same volume."""
    uranium = sum(v for n, v in salt.items() if element(n) == "U")
    left = {n: v for n, v in salt.items() if element(n) != "U"}
    left["F19"] -= 4 * uranium
    more = salt_volume(salt, temperature) / salt_volume(left, temperature)
    return {n: more * v for n, v in left.items()}


def by_element(salt: dict) -> dict:
    """Atoms per element, isotopes added up."""
    total: dict = {}
    for name, amount in salt.items():
        total[element(name)] = total.get(element(name), 0.0) + amount
    return total


def salt_volume(salt: dict, temperature: float) -> float:
    """m^3, from the molar volumes of the four fluorides that make up nearly all of the salt."""
    atoms, molar = by_element(salt), fuel_data()["molar_volume"](temperature)
    return sum(atoms.get(CATION[n], 0.0) * v for n, v in molar.items()) / AVOGADRO * 1e-6


def mole_fractions(salt: dict) -> dict:
    """Of the main fluorides, of all trivalent ones and of the rest, the dissolved gases left out."""
    atoms = {n: v for n, v in by_element(salt).items()
             if n not in ("n", "H", "He", "O", "F", "N", "C", "Ne", *GASES)}
    total = sum(atoms.values())
    named = {"LiF": ("Li",), "BeF2": ("Be",), "ZrF4": ("Zr",), "UF4": ("U",), "PuF3": ("Pu",),
             "trifluorides": tuple(n for n in TRIVALENT if n != "Pu")}
    out = {n: sum(atoms.get(e, 0.0) for e in members) / total for n, members in named.items()}
    out["rest"] = 1 - sum(out.values())
    return out


@dataclass(frozen=True)
class Rates:
    """Cross sections in the salt in two groups, below and above CUT, and what the rest of the core
    takes. The thermal flux follows from its own balance: what slows down goes with the epithermal
    flux, what is lost with the absorbers in the salt. More fuel therefore means less thermal flux,
    which about halves the worth of added fuel.
    """

    thermal: dict  # {(nuclide, reaction): m^2}, over the flux below CUT
    epithermal: dict  # the same above it
    nu: dict  # {nuclide: neutrons per fission}
    slowing: float  # neutrons that slow down past CUT per epithermal flux, m^2
    outside: tuple[float, float]  # lost to graphite and leakage per flux of each group, m^2

    @classmethod
    def balanced(cls, k: float, salt: dict, thermal: dict, epithermal: dict, nu: dict,
                 ratio: float, thermal_share: float) -> "Rates":
        """With losses outside the salt such that this salt has the keff of the transport run.

        `ratio`: thermal over epithermal flux; `thermal_share`: of the losses outside the salt."""
        made, lost = _balance(salt, thermal, epithermal, nu, ratio)
        rest = made / k - lost
        if rest <= 0:
            raise ValueError(f"the salt alone takes more neutrons than keff {k} allows")
        outside = (rest * thermal_share / ratio, rest * (1 - thermal_share))
        absorbed = _balance(salt, thermal, {}, nu, 1.0)[1]
        return cls(thermal, epithermal, nu, ratio * (absorbed + outside[0]), outside)

    def ratio(self, salt: dict) -> float:
        """Thermal over epithermal flux in the salt."""
        return self.slowing / (_balance(salt, self.thermal, {}, self.nu, 1.0)[1] + self.outside[0])

    def micro(self, ratio: float) -> dict:
        """One-group cross sections over the whole flux with this ratio."""
        names = self.thermal.keys() | self.epithermal.keys()
        return {n: (self.thermal.get(n, 0.0) * ratio + self.epithermal.get(n, 0.0)) / (1 + ratio)
                for n in names}

    def neutrons(self, salt: dict) -> tuple[float, float, float]:
        """Made, lost, and lost outside the salt, per unit of the whole flux in the salt, m^2."""
        ratio = self.ratio(salt)
        made, lost = _balance(salt, self.thermal, self.epithermal, self.nu, ratio)
        rest = self.outside[0] * ratio + self.outside[1]
        return tuple(v / (1 + ratio) for v in (made, lost + rest, rest))


def _balance(salt, thermal, epithermal, nu, ratio):
    """Neutrons made and lost in the salt for an epithermal flux of one."""
    made = lost = 0.0
    for group, flux in ((thermal, ratio), (epithermal, 1.0)):
        for (name, reaction), sigma in group.items():
            rate = salt.get(name, 0.0) * sigma * flux
            lost += rate * TAKES.get(reaction, 1)
            if reaction == "fission":
                made += rate * nu.get(name, 0.0)
    return made, lost


def keff(salt: dict, rates: Rates) -> float:
    made, lost, _ = rates.neutrons(salt)
    return made / lost


def that_matter(salts: list[dict], micro: dict, share: float = 1e-6) -> list[str]:
    """Nuclides that take more than this share of the neutrons in one of these salts, and all
    from uranium to curium for which there are data."""
    chosen = {n for n, _ in micro if element(n) in ("U", "Np", "Pu", "Am", "Cm")}
    chosen |= {"Li6", "Li7", "Be9", "F19", *ZIRCONIUM}
    for salt in salts:
        taken: dict = {}
        for (name, _), sigma in micro.items():
            taken[name] = taken.get(name, 0.0) + sigma * salt.get(name, 0.0)
        least = share * sum(taken.values())
        chosen |= {n for n, v in taken.items() if v > least}
    return sorted(chosen)


class NoFeed(ValueError):
    """No feed within the limit of a step ends at the wanted keff: a result, not a fault."""


def expected_miss(found: float, model: float, span: float, before: float) -> float:
    """What a run missed the balance by, it will miss again, but not more after a longer step.

    `found`: keff of the run; `model`: what `advance` gave for it; `span` and `before`: length of
    the next step and of the one before."""
    return (found - model) * min(span / before, 1.0)


@dataclass(frozen=True)
class Step:
    salt: dict  # atoms
    removed: dict  # atoms in the off-gas, on the filters and in the stored salt, of this step
    discarded: dict  # heavy atoms among them: all in the stored salt
    feed: float  # atoms of uranium per second
    keff: float  # that the rates give for the salt at the end
    fissions: float
    flux: float  # mean over all salt, in the core and out of it, 1/(m^2 s)


def advance(chain: Chain, salt: dict, rates: Rates, power: float, duration: float, aim: float,
            temperature: float = 911.0, purge: float = 0.0, carrier: dict | None = None) -> Step:
    """Burn at a mean `power` (W) for `duration` (s) with the constant feed that ends at
    keff = `aim`, or without feed if keff is above it anyway. The flux is constant over the step and has
    the mean of the spectra at its start and end.

    `purge`: share of the salt per second that is replaced by the fresh `carrier` melt, besides
    what the feed displaces. Its uranium goes to storage with it.

    Raises `NoFeed` if no feed up to MOST_FEED reaches `aim`."""
    if purge and not carrier:
        raise ValueError("a purge needs the carrier melt that replaces the salt")
    data = fuel_data()
    molar = data["molar_volume"](temperature)
    lithium = (1 - data["feed_uranium_fraction"]) / data["feed_uranium_fraction"]  # LiF per UF4
    added = (molar["UF4"] + lithium * molar["LiF"]) * 1e-6 / AVOGADRO  # m^3 per atom of U
    weight = data["feed_enrichment"]
    light = weight / (weight + (1 - weight) * FEED_ISOTOPE)  # atom fraction of U-235
    li6 = 1 - _lithium7()
    held = {n: v for n, v in salt.items() if n != "Li6"}
    elements = {element(n) for n in chain.names}
    stripped = {n: 1 / data["gas_removal_time"] for n in GASES}
    stripped |= {n: 1 / data["metal_removal_time"] for n in METALS}
    first = rates.ratio(salt)
    # fissions that give the power; the energy of one hardly depends on the nuclide
    splits = {n: salt.get(n, 0.0) * rates.micro(first).get((n, "fission"), 0.0)
              for n in chain.fission_q}
    each = sum(splits[n] * q for n, q in chain.fission_q.items()) / sum(splits.values())
    wanted = power * duration / each
    # The additive volume lies 4 % off that of the specification. What share of the salt a drop of
    # feed displaces is therefore taken with that law on both sides.
    basis = salt_volume(salt, temperature)

    def burn(feed: float, scale: float, ratio: float):
        """`scale`: flux over the one that gives the power with the salt of the start."""
        bleed = feed * added / basis + purge
        micro = rates.micro(ratio)
        heat = sum(salt.get(n, 0.0) * micro.get((n, "fission"), 0.0) * q
                   for n, q in chain.fission_q.items())
        inflow = {n: purge * v for n, v in (carrier or {}).items() if n != "Li6"} if purge else {}
        if feed:
            fuel = {"U235": feed * light, "U238": feed * (1 - light),
                    "Li7": feed * lithium * (1 - li6), "F19": feed * (4 + lithium)}
            inflow = {n: inflow.get(n, 0.0) + fuel.get(n, 0.0) for n in inflow.keys() | fuel}
        result = deplete(
            chain, {n: v for n, v in micro.items() if n[1] in REACTIONS}, held,
            scale * power, duration,
            feed=inflow,
            removal={e: bleed + stripped.get(e, 0.0) for e in elements
                     if bleed + stripped.get(e, 0.0) > 0},
        )
        # Li-6: the chain lacks its reaction to tritium, and He-6 decays to it at once
        flux = scale * power / heat
        gain = flux * salt.get("Be9", 0.0) * micro.get(("Be9", "(n,a)"), 0.0)
        gain += feed * lithium * li6 + (purge * carrier["Li6"] if purge else 0.0)
        loss = flux * micro.get(("Li6", "(n,t)"), 0.0) + bleed
        grown = gain * (-np.expm1(-loss * duration) / loss if loss > 0 else duration)
        after = dict(result.salt)
        after["Li6"] = salt.get("Li6", 0.0) * np.exp(-loss * duration) + grown
        return result, after, flux

    uranium = by_element(salt)["U"]
    limit = MOST_FEED * basis / added / uranium

    def missed(x):
        """`x`: uranium fed over uranium there, scale of the flux, change of the flux ratio."""
        state = burn(x[0] * uranium / duration, x[1], first * x[2])
        k = keff(state[1], rates)
        return state, k, np.array([
            k - aim, state[0].fissions / wanted - 1 if power > 0 else x[1] - 1,
            (1 + rates.ratio(state[1]) / first) / 2 - x[2],
        ])

    def settled(fed, x):
        """Scale and flux ratio for a given feed, starting from those of `x`."""
        x = np.array([fed, *x[1:]])
        for _ in range(60):
            state, k, error = missed(x)
            if abs(error[1:]).max() < TOLERANCE:
                return x, state, k, error
            x += [0.0, x[1] / (1 + error[1]) - x[1], error[2]]
        raise RuntimeError(f"flux and spectrum of a step do not settle with a feed of {fed:.3g}")

    x, state, k, error = settled(0.0, np.ones(3))  # without feed first
    if k < aim:
        x, state, k = _fed(missed, x, error, limit) or _scanned(settled, x, aim, limit)
    feed = float(x[0] * uranium / duration)
    result, after, flux = state
    known = chain.heavy
    heavy = {n: v for n, v in result.removed.items() if n in known}
    return Step(after, result.removed, heavy, feed, k, result.fissions, flux)


def _fed(missed, x, error, limit):
    """Broyden's method for the feed: a Jacobian from small changes, then updated with every step.
    Fast, but it finds nothing close to the highest keff that feed can give; then None."""
    small = np.array([1e-3, 1e-2, 1e-2])
    jacobian = np.column_stack([
        (missed(x + size * axis)[2] - error) / size
        for axis, size in zip(np.eye(3), small, strict=True)
    ])
    for _ in range(25):
        step = -np.linalg.solve(jacobian, error)
        step /= max(1.0, *(abs(step) / 0.3))
        x = x + step
        if not 0 <= x[0] <= limit or min(x[1:]) <= 0:
            return None
        before = error
        state, k, error = missed(x)
        if abs(error).max() < TOLERANCE:
            return x, state, k
        jacobian += np.outer(error - before - jacobian @ step, step) / (step @ step)
    return None


def _scanned(settled, x, aim, limit):
    """The least feed that gives keff `aim`, from a scan of all feeds up to `limit`."""
    feeds = np.linspace(0.0, limit, 21)
    points = [settled(0.0, x)]
    while points[-1][2] < aim and len(points) < len(feeds):
        points.append(settled(feeds[len(points)], points[-1][0]))
    if points[-1][2] < aim:  # the highest keff may lie between two feeds of the scan
        best = int(np.argmax([p[2] for p in points]))
        near = points[best][0]
        top = minimize_scalar(
            lambda fed: -settled(fed, near)[2], method="bounded",
            bounds=(feeds[max(best - 1, 0)], feeds[min(best + 1, len(feeds) - 1)]))
        if -top.fun < aim:
            raise NoFeed(f"no feed gives keff {aim:.4f}; the highest is {-top.fun:.4f}")
        points = [points[0], settled(top.x, near)]
    low, high = points[-2], points[-1]
    fed = brentq(lambda fed: settled(fed, low[0])[2] - aim, low[0][0], high[0][0], xtol=1e-9)
    return settled(fed, low[0])[:3]


@lru_cache(maxsize=1)
def _lithium7() -> float:
    from minor.adapters.openmc_msre import load_spec

    return load_spec()["salt"]["li7_atom_fraction"]
