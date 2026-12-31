"""Depletion of the fuel salt with continuous feed and removal.

dN/dt = A N + feed, solved with the 16th order Chebyshev rational approximation (Pusa 2016;
coefficients as in OpenMC, MIT licence). The flux is scaled at every step so the fissions give
the chosen power at the start of the step; it stays the same within the step, so long steps
deliver less than asked (1 % in one step of a year, 6 % in one of five). Atoms removed from the salt are kept in a second compartment where they only
decay. Two counters are solved with the amounts, fissions and heavy atoms lost to reactions
whose product the chain does not hold, so the balance of heavy atoms can be checked.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, eye_array
from scipy.sparse.linalg import splu

HEAVY = 80  # atomic number from which a nuclide counts as heavy; fission products are below

_ALPHA = np.array([
    5.464930576870210e+3 - 3.797983575308356e+4j, 9.045112476907548e+1 - 1.115537522430261e+3j,
    2.344818070467641e+2 - 4.228020157070496e+2j, 9.453304067358312e+1 - 2.951294291446048e+2j,
    7.283792954673409e+2 - 1.205646080220011e+5j, 3.648229059594851e+1 - 1.155509621409682e+2j,
    2.547321630156819e+1 - 2.639500283021502e+1j, 2.394538338734709e+1 - 5.650522971778156e+0j,
])
_THETA = np.array([
    3.509103608414918 + 8.436198985884374j, 5.948152268951177 + 3.587457362018322j,
    -5.264971343442647 + 16.22022147316793j, 1.419375897185666 + 10.92536348449672j,
    6.416177699099435 + 1.194122393370139j, 4.993174737717997 + 5.996881713603942j,
    -1.413928462488886 + 13.49772569889275j, -10.84391707869699 + 19.27744616718165j,
])
_ALPHA0 = 2.124853710495224e-16

_SYMBOLS = (
    "n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge "
    "As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm "
    "Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U "
    "Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()


def element(name: str) -> str:
    return name.rstrip("0123456789").split("_")[0].rstrip("0123456789")


@dataclass(frozen=True)
class Chain:
    names: tuple[str, ...]
    decay: dict  # parent: (decay constant 1/s, {product: branching ratio})
    reactions: tuple  # (parent, reaction, product or None, branching ratio)
    yields: dict  # fissile parent: {product: atoms per fission}
    fission_q: dict  # fissile parent: J per fission

    @property
    def heavy(self) -> frozenset:
        return frozenset(n for n in self.names if _SYMBOLS.index(element(n)) >= HEAVY)


@dataclass(frozen=True)
class Depleted:
    salt: dict  # nuclide: atoms
    removed: dict  # nuclide: atoms taken out of the salt and still there after decay
    fissions: float
    lost_heavy: float


def _cram(matrix, amounts, dt):
    a = (matrix * dt).tocsc()
    identity = eye_array(a.shape[0], format="csc")
    y = amounts.astype(float)
    for alpha, theta in zip(_ALPHA, _THETA, strict=True):
        y = y + 2 * np.real(alpha * splu((a - theta * identity).tocsc()).solve(y.astype(complex)))
    return y * _ALPHA0


REACTIONS = ("(n,gamma)", "(n,2n)", "(n,p)", "(n,a)", "(n,3n)", "(n,4n)", "fission")


def check(chain: Chain, micro: dict, amounts: dict, power: float, duration: float, steps: int,
          feed: dict, removal: dict):
    """Raise ValueError for input that would be ignored or give nonsense."""
    names = set(chain.names)
    for name in (*amounts, *feed, *(nuclide for nuclide, _ in micro)):
        if name not in names:
            raise ValueError(f"the chain does not know {name}")
    for name, value in (*amounts.items(), *feed.items()):
        if not (np.isfinite(value) and value >= 0):
            raise ValueError(f"amounts and feed must be >= 0, got {value} for {name}")
    for (nuclide, reaction), sigma in micro.items():
        if reaction not in REACTIONS:
            raise ValueError(f"unknown reaction {reaction} of {nuclide}")
        if not (np.isfinite(sigma) and sigma >= 0):
            raise ValueError(f"cross section of {nuclide} {reaction} must be >= 0, got {sigma}")
    known = {element(name) for name in chain.names}
    for name, rate in removal.items():
        if name not in known:
            raise ValueError(f"removal of unknown element {name}")
        if not (np.isfinite(rate) and rate >= 0):
            raise ValueError(f"removal rates must be >= 0 1/s, got {rate} for {name}")
    if not (np.isfinite(power) and power >= 0):
        raise ValueError(f"power must be >= 0 W, got {power}")
    if not (np.isfinite(duration) and duration > 0 and steps >= 1):
        raise ValueError(f"duration must be > 0 s and steps >= 1, got {duration}, {steps}")


def deplete(
    chain: Chain, micro: dict, amounts: dict, power: float, duration: float, *, steps: int = 1,
    feed: dict | None = None, removal: dict | None = None,
) -> Depleted:
    """`micro` is {(nuclide, reaction): one-group cross section, m^2}; `amounts` in atoms;
    `feed` {nuclide: atoms/s}; `removal` {element: 1/s}; `power` W, `duration` s."""
    feed, removal = feed or {}, removal or {}
    check(chain, micro, amounts, power, duration, steps, feed, removal)
    index = {name: i for i, name in enumerate(chain.names)}

    n = len(chain.names)
    heavy_names = chain.heavy
    heavy = np.array([name in heavy_names for name in chain.names])
    fed, fissions_at, lost_at = 2 * n, 2 * n + 1, 2 * n + 2  # rows after salt and removed
    size = 2 * n + 3
    rate_out = np.array([removal.get(element(name), 0.0) for name in chain.names])

    # The feed hangs on one extra component. Its size is that of the total feed, so that its
    # column is of order 1: with a component of 1 the pivoting of the solver picks the huge
    # feed entries and round-off destroys the solution.
    scale = sum(feed.values()) * duration or 1.0

    def entries(flux):
        rows, columns, values = [], [], []

        def add(row, column, value):
            rows.append(row)
            columns.append(column)
            values.append(value)

        for parent, (constant, products) in chain.decay.items():
            i = index[parent]
            given = sum(products.values())
            for offset in (0, n):
                add(offset + i, offset + i, -constant)
                for product, branch in products.items():
                    add(offset + index[product], offset + i, constant * branch)
            if heavy[i] and given < 1:  # spontaneous fission or a product not in the chain
                add(lost_at, i, constant * (1 - given))
                add(lost_at, n + i, constant * (1 - given))
        for parent, reaction, product, branch in chain.reactions:
            sigma = micro.get((parent, reaction), 0.0)
            rate = sigma * flux * branch
            if not rate:
                continue
            i = index[parent]
            add(i, i, -rate)
            if reaction == "fission":
                add(fissions_at, i, rate)
                for fragment, value in chain.yields.get(parent, {}).items():
                    add(index[fragment], i, rate * value)
            elif product in index:
                add(index[product], i, rate)
            elif heavy[i]:
                add(lost_at, i, rate)
        for i in np.nonzero(rate_out)[0]:
            add(i, i, -rate_out[i])
            add(n + i, i, rate_out[i])
        for name, value in feed.items():
            add(index[name], fed, value / scale)
        return coo_matrix((values, (rows, columns)), shape=(size, size))

    state = np.zeros(size)
    for name, value in amounts.items():
        state[index[name]] = value
    state[fed] = scale  # a constant, which carries the feed
    fissile = [(index[p], micro.get((p, "fission"), 0.0) * q) for p, q in chain.fission_q.items()]

    for _ in range(steps):
        per_flux = sum(state[i] * value for i, value in fissile)  # W per unit flux
        if power > 0 and not per_flux > 0:
            raise ValueError("power without fissile material")
        state = _cram(entries(power / per_flux if power > 0 else 0.0), state, duration / steps)
        if state.min() < -1e-9 * state.max():
            raise RuntimeError(f"depletion lost accuracy: {state.min():.3g} atoms")
        state = np.maximum(state, 0)  # round-off of the approximation
        state[fed] = scale

    def named(part):
        return {name: float(v) for name, v in zip(chain.names, part, strict=True) if v > 0}

    return Depleted(
        named(state[:n]), named(state[n : 2 * n]), float(state[fissions_at]),
        float(state[lost_at]),
    )
