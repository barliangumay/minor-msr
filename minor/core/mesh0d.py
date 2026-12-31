"""The single-cell core mesh shared by the 0D modules."""

from minor.core.fields import Mesh
from minor.data.reactor import Reactor
from minor.data.salt import Salt


def core_mesh(reactor: Reactor, salt: Salt) -> Mesh:
    density = salt.density(reactor["core_inlet_temperature"].value)
    return Mesh("core", [reactor["fuel_mass_core"].value / density])
