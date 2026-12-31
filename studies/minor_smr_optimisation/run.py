"""Search of MINOR-SMR cores on fits to the OpenMC samples. Writes results.toml.

    PYTHONPATH=. uv run python studies/minor_smr_optimisation/run.py

Every salt fraction, diameter and pitch of a fine grid gets the lowest enrichment at which it is
critical with the reserves. What meets all limits is compared on core volume, U-235 and graphite
life. Three designs are picked from that front; verify.py runs them in OpenMC.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from minor.adapters.openmc_smr import MAX_ENRICHMENT
from minor.design.smr import assess, load_limits, target_keff
from minor.design.surrogate import Kriging, pareto

if __package__ is None:
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
from sample import load_samples

HERE = Path(__file__).parent
NAMES = ("salt_fraction", "diameter", "pitch", "enrichment")
SIGMAS = 2.0  # margin on the fitted coefficients
LONG_LIFE, SHORT_LIFE = 30.0, 4.0  # years: the plant (TM-7207), the MSBR core (ORNL-4541)


def features(design: dict) -> np.ndarray:
    """Rows of inputs in which the outputs are smooth: leakage goes with 1 / size^2."""
    f, d, p, e = np.broadcast_arrays(*(np.asarray(design[n], dtype=float) for n in NAMES))
    return np.stack(
        [np.log(f / (1 - f)), (100 / (d + 40)) ** 2, np.log(p), np.log(e)], axis=-1
    ).reshape(-1, 4)


class Neutronics:
    """Fits of all OpenMC outputs, for flat arrays of designs."""

    def __init__(self, samples: list[dict]):
        columns = {n: np.array([s[n] for s in samples]) for n in samples[0] if n != "stage"}
        x = features(columns)
        self.log_keff = Kriging(x, np.log(columns["keff"]), columns["keff_sigma"] / columns["keff"])
        self.fits = {
            n: Kriging(x, columns[n], columns[f"{n}_sigma"])
            for n in ("salt_coefficient", "total_coefficient")
        }
        self.fits |= {n: Kriging(x, np.log(columns[n]))
                      for n in ("power_peak", "power_radial", "fast_flux")}
        self.range = {n: (columns[n].min(), columns[n].max()) for n in NAMES}

    def keff(self, design):
        return np.exp(self.log_keff(features(design)))

    def enrichment(self, design, keff: float) -> np.ndarray:
        """Lowest enrichment with this keff, nan where none in the sampled range gives it."""
        low, high = self.range["enrichment"]
        grid = np.geomspace(low, min(high, MAX_ENRICHMENT), 40)
        shape = np.broadcast_shapes(*(np.shape(design[n]) for n in NAMES[:3]))
        table = np.stack([self.keff(design | {"enrichment": np.full(shape, e)}) for e in grid])
        above = table >= keff
        first = above.argmax(axis=0)
        found = above.any(axis=0) & (first > 0)
        before = np.maximum(first - 1, 0)
        k0 = np.take_along_axis(table, before[None], 0)[0]
        k1 = np.take_along_axis(table, first[None], 0)[0]
        share = (keff - k0) / np.where(found, k1 - k0, 1)
        return np.where(found, grid[before] * (grid[first] / grid[before]) ** share, np.nan)

    def __call__(self, design) -> dict:
        x = features(design)
        out = {n: self.fits[n](x) for n in ("salt_coefficient", "total_coefficient")}
        out |= {f"{n}_deviation": self.fits[n].deviation(x) for n in tuple(out)}
        return out | {n: np.exp(self.fits[n](x)) for n in ("power_peak", "power_radial", "fast_flux")}


def search(neutronics: Neutronics, limits: dict, keff: float | None = None, points=(41, 85, 81)):
    """All designs of the grid as flat arrays, and the masks of the limits."""
    ends = {n: neutronics.range[n] for n in NAMES[:3]}
    low, high = ends["salt_fraction"]
    ends["salt_fraction"] = low, min(high, limits["salt_fraction_limit"])
    spans = [np.geomspace(*ends[n], k) for n, k in zip(NAMES[:3], points, strict=True)]
    f, d, p = (v.ravel() for v in np.meshgrid(*spans, indexing="ij"))
    design = {"salt_fraction": f, "diameter": d, "pitch": p}
    design["enrichment"] = neutronics.enrichment(design, keff or target_keff(limits))
    known = np.isfinite(design["enrichment"])
    design = {n: v[known] for n, v in design.items()}
    core = neutronics(design)
    all_of = design | core | assess(design, core, limits)
    all_of["web"] = all_of["pitch"] - all_of["channel_diameter"]  # graphite between two channels
    masks = {
        "salt coefficient negative": all_of["salt_coefficient"]
        + SIGMAS * all_of["salt_coefficient_deviation"] < 0,
        "total coefficient negative": all_of["total_coefficient"]
        + SIGMAS * all_of["total_coefficient_deviation"] < 0,
        "graphite temperature": all_of["graphite_temperature"]
        <= limits["graphite_temperature_limit"],
        "channel diameter": all_of["channel_diameter"] >= limits["channel_diameter_limit"],
        "salt velocity": all_of["velocity"] <= limits["salt_velocity_limit"],
        "graphite life of 4 years": all_of["graphite_life"] >= SHORT_LIFE,
    }
    return all_of, masks


def pick(designs: dict) -> dict[str, dict]:
    """Compact: smallest core. Long life: least U-235 with graphite for the plant life.
    Balanced: the point of the front nearest to the best of each cost, on logarithmic scales."""
    def row(index):
        return {n: float(v[index]) for n, v in designs.items()}

    volume, uranium, life = (designs[n] for n in ("core_volume", "u235_mass", "graphite_life"))
    # several designs share the smallest core; take the one with the least U-235
    smallest = np.lexsort((uranium, volume))[0]
    chosen = {"compact": row(smallest)}
    logs = np.log(np.stack([volume, uranium, 1 / np.minimum(life, LONG_LIFE)], axis=1))
    scaled = (logs - logs.min(axis=0)) / np.ptp(logs, axis=0)
    chosen["balanced"] = row(int(np.argmin((scaled**2).sum(axis=1))))
    long = np.flatnonzero(life >= LONG_LIFE)
    if long.size:
        chosen["long_life"] = row(long[np.argmin(uranium[long])])
    return chosen


def front_of(designs: dict) -> np.ndarray:
    # more life than the plant lives is worth nothing
    life = np.minimum(designs["graphite_life"], LONG_LIFE)
    return pareto(np.stack([designs["core_volume"], designs["u235_mass"], -life], axis=1))


def changes(limits: dict) -> dict[str, dict]:
    """What is least sure, one at a time."""
    scaled = {
        "salt conductivity 25 % lower": ("salt_conductivity_factor", 0.75),
        "salt conductivity 25 % higher": ("salt_conductivity_factor", 1.25),
        "graphite conductivity 30 % lower": ("graphite_conductivity", 0.7),
        "channels 25 % wider at least": ("channel_diameter_limit", 1.25),
        "fluence limit 25 % lower": ("graphite_fluence_limit", 0.75),
    }
    out = {name: {key: limits.get(key, 1.0) * factor} for name, (key, factor) in scaled.items()}
    out["salt fraction up to 0.5"] = {"salt_fraction_limit": 0.5}
    out["salt outlet 25 K lower"] = {"outlet_temperature": limits["outlet_temperature"] - 25}
    out["graphite limit 25 K lower"] = {
        "graphite_temperature_limit": limits["graphite_temperature_limit"] - 25}
    for more in (-0.0125, 0.02, 0.05):
        out[f"reserve {more:+g} in keff"] = {"other_reserve": limits["other_reserve"] + more}
    return out


def optimum(neutronics: Neutronics, limits: dict):
    """The designs that meet all limits, the masks of the limits, and the picks."""
    everything, masks = search(neutronics, limits)
    good = np.logical_and.reduce(list(masks.values()))
    if not good.any():
        raise RuntimeError("no design meets all limits")
    allowed = {n: v[good] for n, v in everything.items()}
    keep = front_of(allowed)
    return allowed, masks, pick({n: v[keep] for n, v in allowed.items()})


def picks(neutronics: Neutronics, limits: dict) -> dict:
    return optimum(neutronics, limits)[2]


def at_range_end(neutronics: Neutronics, row: dict) -> list[str]:
    """Inputs of a design that lie at an end of the sampled range: the samples, and not a limit,
    then decide the result."""
    return [n for n in NAMES
            if min(abs(np.log(row[n] / end)) for end in neutronics.range[n]) < 0.01]


def margins(row: dict, neutronics: Neutronics, limits: dict) -> dict:
    """The design as it is, if the salt conducts 25 % worse or better, and the power it may then
    have. Flow follows the power, so the salt keeps its temperatures."""
    design = {n: np.array([row[n]]) for n in NAMES}
    core = neutronics(design)

    def heat(factor, power=1.0):
        changed = {"salt_conductivity_factor": factor, "thermal_power": power * limits["thermal_power"]}
        return float(assess(design, core, limits | changed)["graphite_temperature"][0])

    low, high = 0.2, 1.0
    if heat(0.75, high) > limits["graphite_temperature_limit"]:
        for _ in range(20):
            middle = (low + high) / 2
            fits = heat(0.75, middle) <= limits["graphite_temperature_limit"]
            low, high = (middle, high) if fits else (low, middle)
    return {"graphite_temperature_poor_salt": heat(0.75),
            "graphite_temperature_good_salt": heat(1.25), "power_share_poor_salt": high}


SHOWN = (*NAMES, "core_volume", "power_density", "salt_volume", "u235_mass", "graphite_life",
         "graphite_temperature", "wall_temperature", "hottest_channel", "channel_diameter", "web",
         "velocity", "reynolds", "salt_coefficient", "total_coefficient")


def table(name: str, row: dict, extra: str = "") -> str:
    return "\n".join([f"\n[{name}]{extra}", *(f"{n} = {row[n]:.4g}" for n in SHOWN)])


def main():
    limits, samples = load_limits(), load_samples()
    neutronics = Neutronics(samples)
    allowed, masks, chosen = optimum(neutronics, limits)
    lines = [
        "# Written by run.py. cm, m^3, MW/m^3, kg, years, K, m/s, 1/K.",
        f"samples = {len(samples)}\ntarget_keff = {target_keff(limits):.4f}",
        "\n[fit]  # rms error on points left out; relative, but 1/K for the coefficients",
        *(f"{n} = {fit.error:.3g}"
          for n, fit in {"keff": neutronics.log_keff, **neutronics.fits}.items()),
        "\n[limits]  # share of the critical designs of the grid that meets each",
        *(f'"{n}" = {m.mean():.3f}' for n, m in masks.items()),
        f"all = {np.logical_and.reduce(list(masks.values())).mean():.3f}",
    ]
    lines += [table(f"design.{n}", row) for n, row in chosen.items()]
    for name, row in chosen.items():
        lines += [f"\n[margin.{name}]  # salt conductivity 25 % lower (poor) and higher (good)",
                  f"at_range_end = {at_range_end(neutronics, row)}".replace("'", '"'),
                  *(f"{n} = {v:.4g}" for n, v in margins(row, neutronics, limits).items())]
    # the cheapest core for each graphite life
    lines.append("\n# least U-235, and smallest core, whose graphite lasts at least so long")
    for life in (5, 10, 15, 20, 25, 30):
        enough = np.flatnonzero(allowed["graphite_life"] >= life)
        if not enough.size:
            continue
        least = enough[np.argmin(allowed["u235_mass"][enough])]
        small = enough[np.lexsort((allowed["u235_mass"][enough], allowed["core_volume"][enough]))[0]]
        for kind, i in (("least_u235", least), ("smallest", small)):
            lines.append("\n".join([
                f'\n[[life]]\nyears = {life}\nkind = "{kind}"',
                *(f"{n} = {allowed[n][i]:.4g}" for n in SHOWN[:9]),
            ]))
    lines.append("\n# the three picks again with one value changed")
    cases = changes(limits)
    with ProcessPoolExecutor(6) as pool:
        again = pool.map(picks, [neutronics] * len(cases), [limits | v for v in cases.values()])
    for change, rows in zip(cases, again, strict=True):
        for name, row in rows.items():
            lines.append("\n".join([
                f'\n[[sensitivity]]\nchange = "{change}"\ndesign = "{name}"',
                *(f"{n} = {row[n]:.4g}" for n in SHOWN[:9]),
            ]))
    (HERE / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
