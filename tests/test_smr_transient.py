"""Step 10g: a moving rod in the R-Z kinetics of MINOR-SMR, on small made-up tables."""

import numpy as np
import pytest

from minor.core.grid import Grid
from minor.neutronics import smr_transient as transient
from minor.neutronics.msre_rz import mixed

RADIUS = 1.0  # m, core; a 0.5 m reflector around it


def _table(absorber: float):
    """Two groups; `absorber` 1/m adds thermal removal on the axis of the core."""
    r_edges = np.array([0.0, 0.25, RADIUS, 1.5])
    z_edges = np.array([-1.5, -RADIUS, RADIUS, 1.5])
    fuel = np.zeros((3, 3), bool)
    fuel[1, :2] = True
    removal = np.stack([np.where(fuel, 3.0, 2.6), np.where(fuel, 7.0, 0.5)])
    removal[1, 1, 0] += absorber
    scatter = np.zeros((2, 2, 3, 3))
    scatter[0, 1] = 2.5
    beta = np.zeros((2, 2, 3, 3))
    beta[0], beta[1] = 0.002, 0.004
    return {
        "r_edges": r_edges,
        "z_edges": z_edges,
        "diffusion": np.stack([np.full((3, 3), 0.015), np.full((3, 3), 0.01)]),
        "removal": removal,
        "production": np.stack([np.where(fuel, 0.4, 0.0), np.where(fuel, 9.0, 0.0)]),
        "kappa": np.stack([np.where(fuel, 0.4, 0.0), np.where(fuel, 9.0, 0.0)]),
        "scatter": scatter,
        "chi": np.array([1.0, 0.0]),
        "chi_delayed": np.array([[1.0, 0.0], [1.0, 0.0]]),
        "beta": beta,
        "inverse_velocity": np.stack([np.full((3, 3), 1e-6), np.full((3, 3), 3e-4)]),
        "decay": np.array([0.08, 1.2]),
    }


OUT, FULL = _table(0.0), _table(4.0)
GRID = Grid(12, 18, 1.5, 3.0, radial=True)  # edges at r = 0.25, 1.0 and y = 0.5, 2.5


def _rod(tip):
    return transient.blend(GRID, OUT, FULL, tip, RADIUS)


@pytest.mark.parametrize("tip, table", [(RADIUS, OUT), (-RADIUS, FULL)])
def test_ends_of_the_travel_are_the_two_tables(tip, table):
    for name, values in _rod(tip).items():
        if name in ("production", "removal", "kappa", "scatter"):
            np.testing.assert_allclose(values, mixed(GRID, _base(table), name), rtol=1e-12)


def _base(table):
    return {f"base_{n}": table[n] for n in ("removal", "production", "kappa", "scatter")} | {
        "r_edges": table["r_edges"], "z_edges": table["z_edges"]}


def test_cut_cell_is_weighted_by_the_share_below_the_tip():
    cell = 3.0 / 18
    low, high, quarter = (_rod(t)["removal"][1, 9, 0] for t in (cell, 0.0, 0.75 * cell))
    assert quarter == pytest.approx(high + 0.75 * (low - high), rel=1e-12)


def test_tip_outside_the_core_is_refused():
    with pytest.raises(ValueError, match="tip"):
        _rod(1.2)


@pytest.mark.parametrize("flow", [None, (4.0, 3.0)])
def test_a_rod_held_still_changes_nothing(flow):
    start = transient.steady(GRID, OUT, FULL, 0.0, RADIUS, flow)
    power = transient.march(start, lambda t: 0.0, 0.05, 40, floor=0.0)
    np.testing.assert_allclose(power, 1.0, rtol=1e-6)  # the target of the plan


def test_flow_carries_delayed_neutrons_out():
    rest = transient.steady(GRID, OUT, FULL, 0.0, RADIUS)
    flowing = transient.steady(GRID, OUT, FULL, 0.0, RADIUS, (4.0, 3.0))
    lost = (1 / flowing.k - 1 / rest.k)
    assert 0 < lost < 0.006


def test_at_rest_k_is_that_of_the_static_solve():
    from minor.neutronics.diffusion import solve_eigen

    start = transient.steady(GRID, OUT, FULL, 0.0, RADIUS)
    c = _rod(0.0)
    static = solve_eigen(GRID, c["diffusion"], c["removal"], c["scatter"], c["production"],
                         OUT["chi"], tolerance=1e-10)
    assert start.k == pytest.approx(static.k, rel=1e-6)


def test_small_withdrawal_follows_point_kinetics():
    start = transient.steady(GRID, OUT, FULL, 0.0, RADIUS)
    moved = 0.02
    power = transient.march(start, lambda t: moved, 0.005, 200)
    after = transient.steady(GRID, OUT, FULL, moved, RADIUS)
    worth = 1 / start.k - 1 / after.k
    expected = transient.point_kinetics(start, worth, 1.0)
    assert power[-1] > 1
    assert power[-1] == pytest.approx(expected, rel=0.05)


def test_a_held_rod_on_a_graded_mesh_is_solved():
    """Round-off leaves a floor in the plain residual of thin cells."""
    from minor.core.grid import GradedGrid, refine

    grid = GradedGrid(
        refine(np.linspace(0, 1.5, 13), [0.25, 1.0], 3e-6),
        refine(np.linspace(0, 3.0, 19), [0.5, 1.5, 2.5], 3e-6),
        radial=True,
    )
    start = transient.steady(grid, OUT, FULL, 0.0, RADIUS)
    np.testing.assert_allclose(transient.march(start, lambda t: 0.0, 0.1, 10, floor=0.0), 1.0, rtol=1e-6)


def _black():
    """Tables with a rod so strong that the flux falls inside it within millimetres."""
    out, full = _table(0.0), _table(0.0)
    full["removal"] = full["removal"].copy()
    full["removal"][1, 1, 0] += 2000.0
    return out, full


def _mesh(finest):
    from minor.core.grid import GradedGrid, refine

    def at(tip):
        return GradedGrid(
            refine(np.linspace(0, 1.5, 13), [0.25, 1.0], finest),
            refine(np.linspace(0, 3.0, 19), [0.5, 2.5, 1.5 + tip], finest),
            radial=True,
        )

    return at


def _worth(mesh, tip):
    out, full = _black()
    k0, k1 = (transient.steady(mesh, out, full, t, RADIUS).k for t in (0.0, tip))
    return 1 / k0 - 1 / k1


def test_a_mesh_that_follows_the_tip_gives_a_worth_that_stays_put():
    tip = 0.05
    fine, coarse = _worth(_mesh(3e-4), tip), _worth(_mesh(3e-3), tip)
    assert coarse == pytest.approx(fine, rel=0.05)
    fixed = _mesh(3e-3)(0.0)  # fine at the start only: the end of the rod then cuts a wide cell
    assert abs(_worth(fixed, tip) / fine - 1) > 0.1


def test_a_moving_mesh_ends_where_the_static_solve_says():
    out, full = _black()
    mesh = _mesh(3e-3)
    start = transient.steady(mesh, out, full, 0.0, RADIUS)
    moved = 0.01
    power = transient.march(start, lambda t: moved * min(t / 0.05, 1.0), 0.005, 200)
    after = transient.steady(mesh, out, full, moved, RADIUS)
    expected = transient.point_kinetics(start, 1 / start.k - 1 / after.k, 1.0)
    assert power[-1] == pytest.approx(expected, rel=0.05)


def test_moving_values_to_another_mesh_keeps_their_integral():
    old, new = _mesh(3e-3)(0.0), _mesh(3e-3)(0.3)
    values = np.random.default_rng(1).random((2, *old.shape))
    found = transient.remap(values, old, new)
    for a, b in zip(values, found, strict=True):
        assert (b * new.volumes).sum() == pytest.approx((a * old.volumes).sum(), rel=1e-12)


def test_delayed_neutrons_leave_and_return_in_balance():
    """Made = decayed in the core + decayed on the way round."""
    start = transient.steady(GRID, OUT, FULL, 0.0, RADIUS, (4.0, 3.0))
    p = start.problem
    c = _rod(0.0)
    made = (c["beta"] * c["production"] * start.flux).sum(axis=1)[p.fuel] / start.k
    volumes = GRID.volumes[p.fuel]
    inside = p.decay * (start.precursors * volumes).sum(axis=(1, 2))
    flow = p.speed * GRID.volumes[p.fuel][0].sum() / p.dz[0, 0]  # m^3/s through the core
    lost = flow * p.outlet(start.precursors) * (1 - p.returned)
    np.testing.assert_allclose(inside + lost, (made * volumes).sum(axis=(1, 2)), rtol=1e-9)
