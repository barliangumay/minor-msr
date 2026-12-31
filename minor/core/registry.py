"""Register physics modules and assemble them from a configuration."""

import inspect
from collections.abc import Callable

from minor.core.config import SLOTS, Config
from minor.core.module import PhysicsModule

_REGISTRY: dict[tuple[str, str], Callable[..., PhysicsModule]] = {}


def register(slot: str, name: str, factory: Callable[..., PhysicsModule]) -> None:
    if slot not in SLOTS:
        raise ValueError(f"unknown slot {slot!r}, expected one of {list(SLOTS)}")
    if (slot, name) in _REGISTRY:
        raise ValueError(f"module {slot}.{name} is already registered")
    _REGISTRY[slot, name] = factory


def build_modules(config: Config) -> dict[str, PhysicsModule]:
    for slot, table in config.tables.items():
        for name in table:
            if (slot, name) not in _REGISTRY:
                raise ValueError(f"settings for unregistered module {slot}.{name}")
    modules = {}
    for slot, name in config.modules.items():
        factory = _REGISTRY.get((slot, name))
        if factory is None:
            choices = sorted(n for s, n in _REGISTRY if s == slot)
            raise ValueError(f"unknown {slot} module {name!r}, expected one of {choices}")
        options = config.options[slot]
        if "reactor" in inspect.signature(factory).parameters:
            if "reactor" in options:
                raise ValueError(f"{slot}.{name}: set 'reactor' at the top of the file, not here")
            options = {**options, "reactor": config.reactor}
        try:
            inspect.signature(factory).bind(**options)
        except TypeError as error:
            raise ValueError(f"bad options for {slot}.{name}: {error}") from error
        modules[slot] = factory(**options)
    _check_connections(modules)
    return modules


def _check_connections(modules: dict[str, PhysicsModule]) -> None:
    producers: dict[str, str] = {}
    for slot, module in modules.items():
        for output in module.outputs:
            if output in producers:
                raise ValueError(
                    f"field {output!r} is produced by both {producers[output]} and {slot}"
                )
            producers[output] = slot
    levels = {slot: level for slot, m in modules.items() if (level := getattr(m, "level", None))}
    if len(set(levels.values())) > 1:
        raise ValueError(f"fuel_temperature: modules of different level cannot share it, got {levels}")
    for slot, module in modules.items():
        for needed in module.inputs - producers.keys():
            raise ValueError(f"{slot} needs field {needed!r}, but no module produces it")
