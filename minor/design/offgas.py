"""Gas taken out of the fuel: transfer to bubbles, charcoal beds, and what they weigh and how warm they get.

Laws and numbers of the MSBR off-gas system, ORNL-4541, chapter 7. Units: m, kg, s, K, W.
"""

import math

FOOT3_PER_POUND = 0.0283168 / 0.453592  # m^3/kg
CHARCOAL_DENSITY = 30 * 0.453592 / 0.0283168  # kg/m^3, 30 lb/ft^3
CHARCOAL_CONDUCTIVITY = 0.03 * 1.730735  # W/(m K), 0.03 Btu/(h ft F)
KRYPTON_SHARE = 1 / 12  # holdup of krypton over that of xenon


def adsorption(temperature: float) -> float:
    """m^3 of gas, at its own state, from which 1 kg of charcoal holds back xenon: ORNL-4541, eq. (2), made for 32 to 140 F, used there up to 500 F."""
    return 3.2e-4 * math.exp(5880 / (1.8 * temperature)) * FOOT3_PER_POUND


def bed_mass(holdup: float, normal_flow: float, temperature: float, pressure: float) -> float:
    """kg of charcoal that keep xenon for `holdup` s. `normal_flow` in m^3/s at 273.15 K and 1 atm."""
    return holdup * normal_flow * temperature / 273.15 * 101325 / pressure / adsorption(temperature)


def centre_rise(heat: float, mass: float, diameter: float) -> float:
    """K from the wall to the middle of a tube full of charcoal that makes `heat` W in `mass` kg."""
    return heat / mass * CHARCOAL_DENSITY * diameter**2 / 16 / CHARCOAL_CONDUCTIVITY


def bubble_time(void: float, bubble: float, transfer: float, solubility: float, bubble_life: float) -> float:
    """s in which bubbles take xenon out of salt: through their surface, then with the bubbles themselves.

    `void`: share of gas; `bubble`: diameter; `transfer`: m/s; `solubility`: concentration in the salt over that in the
    gas; `bubble_life`: s until a bubble is taken out. Slowest decay of the two equations, without decay of xenon.
    """
    into = transfer * 6 / bubble * void  # per atom in the salt
    back, away = transfer * 6 / bubble * solubility, 1 / bubble_life
    half = (into + back + away) / 2
    return 1 / (half - math.sqrt(half**2 - into * away))


def radiating(heat: float, area: float, emissivity: float, sink: float) -> float:
    """K of a surface that gives off `heat` W by radiation to surroundings at `sink`."""
    return (heat / (5.670e-8 * emissivity * area) + sink**4) ** 0.25


def radiating_bundle(heat, inside: float, outside: float, height: float, spacing: float, steel: float, start: float, sink: float,
                     end: float, emissivity: float = 0.4, gas: float = 0.35, layers: int = 16, step: float = 5.0) -> dict[str, float]:
    """A dry module of coils in helium: rings of tubes that make `heat(t)` W and pass it on outwards by radiation.

    `steel`: J/K of all rings; `gas`: W/(m K) of the helium between them; `sink`: K round the module. Nothing leaves inwards.
    Hottest and mean temperature with the times at which they are reached.
    """
    edges = [math.sqrt(inside**2 + (outside**2 - inside**2) * i / layers) for i in range(layers + 1)]  # rings of the same volume
    middle = [(a + b) / 2 for a, b in zip(edges, edges[1:], strict=False)]
    facing = 1 / (2 / emissivity - 1)
    temperature, each, t, best = [start] * layers, steel / layers, 0.0, {"peak": start, "peak_time": 0.0, "outer_peak": start}
    while t < end:
        out = []
        for i in range(layers):
            hot = temperature[i]
            if i == layers - 1:
                out.append(5.670e-8 * emissivity * 2 * math.pi * outside * height * (hot**4 - sink**4))
                continue
            cold, distance = temperature[i + 1], middle[i + 1] - middle[i]
            rows = distance / spacing  # sheets of tubes that the radiation has to pass
            flux = facing * 5.670e-8 * (hot**4 - cold**4) / rows + gas * (hot - cold) / distance
            out.append(flux * 2 * math.pi * edges[i + 1] * height)
        made = heat(t) / layers
        temperature = [now + step * (made + (out[i - 1] if i else 0.0) - out[i]) / each for i, now in enumerate(temperature)]
        t += step
        if temperature[0] > best["peak"]:
            best |= {"peak": temperature[0], "peak_time": t}
        best["outer_peak"] = max(best["outer_peak"], temperature[-1])
        if temperature[0] > 1033 and "passes_1033_K" not in best:
            best["passes_1033_K"] = t
    return best
