"""Coefficients of the lower levels, computed from the R-Z (L2) solution of the MSRE.

Temperature coefficients are eigenvalue differences for a uniform change of the salt or the
graphite; the fission shares are the power in each part of the loop. Generation time and
effective delayed fractions are weighted with the adjoint flux (static fuel). The weights of the
temperature fields are those of the coupled solution at design power. The decay
constants are those of ENDF/B-VII.1, which the fractions belong to.

    uv run python -m minor.coupling.coefficients   # writes reactors/msre_l2.toml
"""

import re
from importlib.resources import files

import numpy as np

from minor.coupling.msre import solve_msre_coupled
from minor.data.reactor import OPTIONAL_UNITS, load_reactor
from minor.neutronics.diffusion import solve_eigen
from minor.neutronics.msre_rz import cross_sections, load_msre_xs, mixed, msre_grid, solve_msre

COEFFICIENTS = (
    "fuel_temperature_coefficient", "graphite_temperature_coefficient", "generation_time",
    "delayed_fractions", "decay_constants",
)
SOURCE = "MINOR L2: R-Z diffusion with OpenMC cross sections (minor/coupling/coefficients.py)"


def kinetics(xs: dict, grid) -> dict:
    """Generation time (s), effective delayed fractions and their decay constants (1/s)."""
    c = cross_sections(grid, xs)
    base = solve_msre(grid, xs)
    spectrum = np.broadcast_to(c["chi"][:, None, None], base.flux.shape)
    # the adjoint problem: scattering reversed, fission spectrum and production exchanged
    adjoint = solve_eigen(
        grid, c["diffusion"], c["removal"], c["scatter"].swapaxes(0, 1), spectrum,
        c["production"], tolerance=1e-8,
    )
    volumes = grid.volumes
    importance = adjoint.flux * volumes
    produced = (c["production"] * base.flux).sum(axis=0)
    weight = (importance * spectrum * produced).sum()
    slow = mixed(grid, xs, "inverse_velocity")
    born = mixed(grid, xs, "beta") * c["production"] * base.flux  # (I, G, z, r)
    fractions = np.array([
        (importance * chi[:, None, None] * born[i].sum(axis=0)).sum()
        for i, chi in enumerate(xs["base_chi_delayed"])
    ]) / weight
    return {
        "adjoint_k": adjoint.k,
        "generation_time": float((importance * slow * base.flux).sum() / weight),
        "delayed_fractions": fractions,
        "decay_constants": np.asarray(xs["decay_constant"]),
    }


def from_l2(nr: int = 78, nz: int = 118) -> dict:
    xs = load_msre_xs()
    grid = msre_grid(xs, nr, nz)
    base = solve_msre(grid, xs)
    hot = float(xs["temperature"] + xs["step"])
    found = kinetics(xs, grid)
    result = {
        "generation_time": found["generation_time"],
        "delayed_fractions": [float(v) for v in found["delayed_fractions"]],
        "decay_constants": [float(v) for v in found["decay_constants"]],
    }
    for name, kwargs in zip(
        COEFFICIENTS[:2], ({"fuel_temperature": hot}, {"graphite_temperature": hot}), strict=True
    ):
        k = solve_msre(grid, xs, **kwargs).k
        result[name] = float((1 / base.k - 1 / k) / xs["step"])

    heat = base.power * grid.volumes
    z = xs["z_edges"][0] + grid.y
    top, can = xs["z_edges"][-3], xs["r_edges"][3]
    core = np.outer((z > 0) & (z < top), grid.x < can)
    parts = {
        "core": core,
        "upper_plenum": np.outer(z >= top, np.ones(grid.nx, bool)),
        "downcomer": np.outer((z > 0) & (z < top), grid.x >= can),
        "lower_plenum": np.outer(z <= 0, np.ones(grid.nx, bool)),
    }
    result |= temperature_weights(nr, nz)
    total = heat.sum()
    result["fission_fraction"] = {
        name: float(heat[cells].sum() / total) for name, cells in parts.items()
    }
    return result


def temperature_weights(nr: int = 78, nz: int = 118, power: float = 1e7) -> dict:
    """How much more a temperature field counts than a mean, one field at a time.

    `weight` = reactivity of the field / (coefficient x volume mean rise above the inlet in the
    graphite region), for a model that knows one mean temperature (L0). `radial_weight` =
    reactivity of the field / that of the field replaced by its radial mean at each height of
    the graphite region, for a model that resolves the axis (L1).
    """
    xs = load_msre_xs()
    grid = msre_grid(xs, nr, nz)
    hot = solve_msre_coupled(nr, nz, power)
    inlet = load_reactor("msre")["core_inlet_temperature"].value
    z = xs["z_edges"][0] + grid.y
    top, radius = xs["z_edges"][-3], xs["r_edges"][2]
    inside = np.outer((z > 0) & (z < top), grid.x < radius)
    k0 = solve_msre(grid, xs, inlet, inlet).k

    def reactivity(name, field):
        given = {"fuel_temperature": inlet, "graphite_temperature": inlet, name: field}
        return 1 / k0 - 1 / solve_msre(grid, xs, **given).k

    result = {}
    for name, field in (("fuel_temperature", hot.salt_temperature),
                        ("graphite_temperature", hot.graphite_temperature)):
        step = float(xs["step"])
        coefficient = reactivity(name, inlet + step) / step
        mean = np.average((field - inlet)[inside], weights=grid.volumes[inside])
        flat = field.copy()
        for j in np.flatnonzero(inside.any(axis=1)):
            cells = inside[j]
            flat[j, cells] = np.average(field[j, cells], weights=grid.volumes[j, cells])
        full = reactivity(name, field)
        result[f"{name}_weight"] = float(full / (coefficient * mean))
        result[f"{name}_radial_weight"] = float(full / reactivity(name, flat))
    return result


def reactor_text(reactor: str, l2: dict) -> str:
    """The reactor file with the quantities in COEFFICIENTS replaced by the L2 values."""
    path = files("minor.data") / "reactors" / f"{reactor}.toml"
    text = path.read_text(encoding="utf-8")
    text = text.replace("[sources]\n", f'[sources]\nL2 = "{SOURCE}"\n', 1)
    if "\nloop = " not in text:  # L1 takes the loop of the reactor it was made from
        text = re.sub(r"(?m)^(name = .*)$", rf'\1\nloop = "{reactor}"', text, count=1)
    for name in COEFFICIENTS:
        pattern = rf'(\[quantities\.{name}\]\n)(?:#.*\n)*value = .*\n((?:.*\n)*?)source = ".*"\n'
        if isinstance(l2[name], list):
            value = "[" + ", ".join(f"{v:.5g}" for v in l2[name]) + "]"
        else:
            value = f"{l2[name]:.4g}"
        new = rf'\g<1># generated; do not edit\nvalue = {value}\n\g<2>source = "L2"\n'
        text, count = re.subn(pattern, new, text, count=1)
        if count != 1:
            raise ValueError(f"{reactor}: no quantity {name}")
    for name in OPTIONAL_UNITS:
        text += (
            f'\n[quantities.{name}]\n# generated; do not edit\nvalue = {l2[name]:.4g}\n'
            'unit = "1"\nuncertainty = "not_reported"\nsource = "L2"\n'
        )
    return text


def main():
    text = reactor_text("msre", from_l2())
    path = files("minor.data") / "reactors" / "msre_l2.toml"
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
