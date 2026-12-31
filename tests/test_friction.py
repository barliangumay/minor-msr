"""Friction of the loop parts at low flow."""

import numpy as np
import pytest

from minor.data.loop import load_loop, parse_loop
from minor.thermal.friction import pipe, tube_bank
from minor.thermal.loop_1d import Loop1D


def test_pipe_friction_is_laminar_then_blasius():
    assert pipe(500) == pytest.approx(64 / 500)
    assert pipe(1e5) == pytest.approx(0.3164 / 1e5**0.25)


def test_tube_bank_friction_joins_at_the_ends_of_its_ranges():
    for edge in (10, 1e2, 1e3, 1e4):
        assert tube_bank(edge * 0.999, 1.55) == pytest.approx(tube_bank(edge * 1.001, 1.55), rel=0.08)
    # Taborek, 30 degree layout, at a pitch ratio of 1.33: f = 0.486 Re^-0.152
    assert tube_bank(5000, 1.33) == pytest.approx(0.486 * 5000**-0.152)


def test_losses_of_the_msre_loop_stay_below_the_pump_head():
    loop = load_loop("msre")
    assert {loss.law for loss in loop.losses} == {"constant", "pipe", "tube_bank"}
    assert 0.7 * loop.pump_head < sum(loss.head for loss in loop.losses) < loop.pump_head


def test_the_loop_resists_relatively_more_at_low_flow():
    module = Loop1D("msre", flow="momentum")
    salt = np.full(module.mesh.volumes.size, module.inlet)
    design = module.friction(module.mass_flow, salt)
    assert design == pytest.approx(module.pump_pressure, rel=1e-9)
    ratio = module.friction(0.03 * module.mass_flow, salt) / (0.03**2 * design)
    assert 1.4 < ratio < 2.5
    assert module.friction(0.0, salt) == 0.0


def test_colder_salt_resists_more():
    module = Loop1D("msre", flow="momentum")
    cells = module.mesh.volumes.size
    assert module.friction(5.0, np.full(cells, 880.0)) > module.friction(5.0, np.full(cells, 920.0))


def test_an_unknown_friction_law_is_refused():
    from importlib.resources import files

    text = (files("minor.data") / "loops" / "msre.toml").read_text("utf-8")
    with pytest.raises(ValueError, match="law"):
        parse_loop(text.replace('law = "pipe"', 'law = "magic"'))
