"""Run a steady-state case from a configuration file."""

from pathlib import Path

import minor.neutronics.point_kinetics  # noqa: F401  (registers itself)
import minor.neutronics.point_kinetics_1d  # noqa: F401  (registers itself)
import minor.species.decay_heat  # noqa: F401  (registers itself)
import minor.species.xenon  # noqa: F401  (registers itself)
import minor.species.xenon_bubbles  # noqa: F401  (registers itself)
import minor.thermal.loop_1d  # noqa: F401  (registers itself)
import minor.thermal.lumped  # noqa: F401  (registers itself)
from minor.core.config import load_config
from minor.core.fields import Field
from minor.core.mesh0d import core_mesh
from minor.core.registry import build_modules
from minor.coupling.picard import SteadyResult, picard
from minor.data.reactor import load_reactor
from minor.data.salt import load_salt


def run_steady(path: Path, modules=None) -> SteadyResult:
    """`modules` replaces the modules named in the file, for studies that build their own."""
    config = load_config(path)
    method = config.coupling.get("method", "picard")
    if method != "picard":
        raise ValueError(f"{path}: unknown coupling method {method!r}, expected 'picard'")
    modules = build_modules(config) if modules is None else modules
    reactor = load_reactor(config.reactor)
    mesh = core_mesh(reactor, load_salt("msre_fuel"))
    inlet = reactor["core_inlet_temperature"].value
    guess = {
        name: Field(name, [inlet], mesh) for name in ("fuel_temperature", "graphite_temperature")
    }
    return picard(modules, guess, config.coupling.get("tolerance", 1e-6))
