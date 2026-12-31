"""Chromium that fuel salt takes out of Hastelloy N, and fluorine that fission sets free.

Diffusion of chromium: tracer loop of ORNL-4575, p. 52. Units: m, s, K, mol.
"""

import math

# charge of a fission product in reducing fuel salt; noble gases and noble metals carry none
CHARGE = {"Br": -1, "I": -1, "Rb": 1, "Cs": 1, "Sr": 2, "Ba": 2, "Eu": 2, "Sm": 3, "Zr": 4, "Ce": 3} | dict.fromkeys(("Y", "La", "Pr", "Nd", "Pm", "Gd", "Tb", "Dy", "Ho"), 3)


def chromium_diffusion(temperature: float) -> float:
    """m^2/s in Hastelloy N, measured from 960 to 1140 K."""
    return 6.068e-9 * math.exp(-41.48e3 / 1.98720 / temperature)


def stripped(temperature: float, seconds: float) -> dict[str, float]:
    """The surface is held free of chromium, the worst case: metal that would have lost all of it, and the depth where 90 % is left."""
    spread = math.sqrt(chromium_diffusion(temperature) * seconds)
    return {"equivalent": 2 * spread / math.sqrt(math.pi), "gradient": 2 * 1.16309 * spread}  # erf(1.16309) = 0.9


def freed(products: dict[str, float], charge: int = 4) -> float:
    """Fluorine per fission that finds no partner, from atoms of each element per fission. `charge` of the uranium that is gone."""
    return charge - sum(CHARGE.get(element, 0) * number for element, number in products.items())
