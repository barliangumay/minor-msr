"""Heat transfer inside tubes and across tube banks, for sizing heat exchangers."""

import math

LAMINAR, TURBULENT = 2300.0, 4000.0  # Reynolds numbers; between them the two laws are blended

# Taborek, ideal bank in a 30 degree layout: from this Re, factor, power. The table was not found
# in a source that can be read; for Re 300 to 30000 the law is 1 to 10 % below or above ESDU 73031
# and Zukauskas.
_BANK = ((1e3, 0.321, -0.388), (1e2, 0.593, -0.477), (10, 1.360, -0.657), (0, 1.400, -0.667))


def _positive(**numbers: float) -> None:
    for name, value in numbers.items():
        if not 0 < value < math.inf:
            raise ValueError(f"{name} must be finite and > 0, got {value}")


def _gnielinski(reynolds: float, prandtl: float) -> float:
    eighth = (0.79 * math.log(reynolds) - 1.64) ** -2 / 8  # Petukhov friction, smooth tube
    return eighth * (reynolds - 1000) * prandtl / (
        1 + 12.7 * math.sqrt(eighth) * (prandtl ** (2 / 3) - 1)
    )


def tube_nusselt(reynolds: float, prandtl: float) -> float:
    """Developed flow in a smooth tube: 4.36 when laminar, Gnielinski when turbulent."""
    _positive(reynolds=reynolds, prandtl=prandtl)
    if reynolds >= TURBULENT:
        return _gnielinski(reynolds, prandtl)
    share = max(reynolds - LAMINAR, 0) / (TURBULENT - LAMINAR)
    return (1 - share) * 4.36 + share * _gnielinski(TURBULENT, prandtl)


def bank_colburn(reynolds: float, pitch_ratio: float) -> float:
    """Colburn factor h Pr^(2/3) / (cp G) across a bank; Re and G with the speed between tubes."""
    _positive(reynolds=reynolds, pitch_ratio=pitch_ratio)
    factor, power = next((a1, a2) for low, a1, a2 in _BANK if reynolds >= low)
    bend = 1.450 / (1 + 0.14 * reynolds**0.519)
    return factor * (1.33 / pitch_ratio) ** bend * reynolds**power


def wall_resistance(outer: float, inner: float, conductivity: float) -> float:
    """Of a tube wall, in m^2 K/W on its outer area; diameters in m."""
    _positive(outer=outer, inner=inner, conductivity=conductivity)
    if not inner < outer:
        raise ValueError(f"the inner diameter {inner} must be below the outer {outer}")
    return outer / 2 * math.log(outer / inner) / conductivity
