"""Contract check for any physics module, third-party ones included."""

from copy import deepcopy

import numpy as np

from minor.core.fields import Fields
from minor.core.module import PhysicsModule


def _check(condition: bool, reason: str) -> None:
    # not `assert`: the check must still run under `python -O`
    if not condition:
        raise AssertionError(reason)


def _same(a, b, rtol: float = 0.0, atol: float = 0.0) -> bool:
    return a.keys() == b.keys() and all(
        np.shape(a[k]) == np.shape(b[k]) and np.allclose(a[k], b[k], rtol=rtol, atol=atol)
        for k in a
    )


def _same_fields(a: Fields, b: Fields, rtol: float, atol: float) -> bool:
    def close(x, y):
        return (x is None and y is None) or (
            x is not None and y is not None and np.allclose(x, y, rtol=rtol, atol=atol)
        )

    return a.keys() == b.keys() and all(
        a[k].mesh.name == b[k].mesh.name
        and np.array_equal(a[k].mesh.volumes, b[k].mesh.volumes)
        and close(a[k].values, b[k].values)
        and close(a[k].std, b[k].std)
        for k in a
    )


def _check_outputs(module: PhysicsModule, method: str, result: Fields) -> None:
    _check(
        set(result) == set(module.outputs),
        f"{method} returned {sorted(result)}, declared outputs {sorted(module.outputs)}",
    )
    for key, value in result.items():
        _check(value.name == key, f"{method}: output {key!r} holds a field named {value.name!r}")


def check_module_contract(
    module: PhysicsModule,
    inputs: Fields,
    dt: float = 0.1,
    rtol: float = 1e-8,
    atol: float = 1e-12,
    steady_only: bool = False,
) -> None:
    # the module receives only the inputs it declares, optional ones when they are given
    optional = getattr(module, "optional_inputs", frozenset()) & inputs.keys()
    given = {name: inputs[name] for name in module.inputs | optional}
    names = set(given)
    try:
        state, steady = module.solve_steady(given)
        if steady_only:
            again_state, again = module.solve_steady(given)
            _check(set(given) == names, "module changed the inputs mapping")
            _check_outputs(module, "solve_steady", steady)
            _check(
                _same(dict(state), dict(again_state)) and _same_fields(steady, again, 0.0, 0.0),
                "solve_steady is not repeatable for the same inputs",
            )
            return
        before = deepcopy(dict(state))
        first_state, first = module.advance(state, given, dt)
        _check(_same(dict(state), before), "advance mutated the input state")
        second_state, second = module.advance(state, given, dt)
    except KeyError as error:
        raise AssertionError(f"module reads {error}, not in its declared inputs") from error
    _check(set(given) == names, "module changed the inputs mapping")
    _check_outputs(module, "solve_steady", steady)
    _check_outputs(module, "advance", first)
    _check(
        _same(dict(first_state), dict(second_state)) and _same_fields(first, second, 0.0, 0.0),
        "advance is not repeatable for the same state and inputs",
    )
    _check(
        _same(dict(first_state), before, rtol, atol) and _same_fields(first, steady, rtol, atol),
        "advance from the steady state does not stay at the steady state",
    )
