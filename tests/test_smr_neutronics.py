"""Step 10b: group constants of regions, L2 of MINOR-SMR and the multigroup Monte Carlo input."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from minor.adapters import openmc_xs
from minor.core.grid import GradedGrid, Grid, halve, refine
from minor.neutronics import diffusion, smr_rz
from minor.neutronics.diffusion import solve_eigen

GROUPS = 2


class _Tally:
    def __init__(self, mean):
        self.mean = np.asarray(mean, dtype=float)


class _Result:
    """A statepoint of one radial and one axial region, groups ascending in energy as in OpenMC."""

    def __init__(self):
        flux, total = np.array([4.0, 2.0]), np.array([2.0, 0.6])
        produced, energy = np.array([0.8, 0.02]), np.array([8.0, 0.2])
        scattered, slowness = np.array([1.6, 0.5]), np.array([4e-5, 2e-7])
        rates = np.stack([flux, total, produced, energy, scattered, slowness], axis=-1)
        transfer = np.zeros((GROUPS, GROUPS, 2))
        transfer[..., 0] = [[1.6, 0.0], [0.1, 0.4]]  # analog scattering, from, to
        transfer[..., 1] = [[0.0, 0.8], [0.0, 0.02]]  # born in the fast group only
        delayed = np.broadcast_to(produced[:, None] * 0.001, (GROUPS, 6))
        born = np.zeros((GROUPS, 6))
        born[1] = 1.0
        self.tallies = {
            "rates": rates,
            "moments": np.stack([scattered, 0.1 * scattered], axis=-1),
            "transfer": transfer,
            "delayed": delayed,
            "delayed_out": born,
        }

    def get_tally(self, name):
        return _Tally(self.tallies[name])


def test_reduction_gives_fast_group_first_in_per_metre():
    table = openmc_xs.reduce(_Result(), (1, 1, GROUPS))
    np.testing.assert_allclose(table["removal"][:, 0, 0], [(0.6 - 0.4) / 2 * 100, 0.4 / 4 * 100])
    np.testing.assert_allclose(table["diffusion"][:, 0, 0], [2 / (3 * 0.55) / 100, 4 / (3 * 1.84) / 100])
    np.testing.assert_allclose(table["scatter"][0, 1, 0, 0], 0.1 / 2 * 100)
    np.testing.assert_allclose(table["chi"], [1.0, 0.0])
    np.testing.assert_allclose(table["beta"].sum(axis=0), 0.006)


def _table():
    """Core inside a reflector, two groups, constants in 1/m."""
    nz, nr = 3, 2
    fuel = np.zeros((nz, nr), bool)
    fuel[1, 0] = True

    def pick(core, outside):
        return np.where(fuel, core, outside)

    scatter = np.zeros((2, 2, nz, nr))
    scatter[0, 1] = pick(1.0, 1.2)
    return {
        "r_edges": np.array([0.0, 1.0, 1.5]),
        "z_edges": np.array([-1.5, -1.0, 1.0, 1.5]),
        "diffusion": np.stack([pick(0.013, 0.012), pick(0.009, 0.008)]),
        "removal": np.stack([pick(1.3, 1.21), pick(0.8, 0.03)]),
        "production": np.stack([pick(0.2, 0.0), pick(1.3, 0.0)]),
        "kappa": np.stack([pick(2.0, 0.0), pick(13.0, 0.0)]),
        "scatter": scatter,
        "chi": np.array([1.0, 0.0]),
    }


@pytest.mark.parametrize("sp3", [False, True])
def test_solver_uses_the_region_constants(sp3):
    table = _table()
    core = smr_rz.solve(table, 30, 60, sp3=sp3)  # edges of the regions fall on cell faces
    grid = smr_rz.grid_of(table, 30, 60)

    def spread(a):
        return np.repeat(np.repeat(a, [10, 40, 10], axis=-2), [20, 10], axis=-1)

    direct = solve_eigen(
        grid, spread(table["diffusion"]), spread(table["removal"]), spread(table["scatter"]),
        spread(table["production"]), table["chi"], tolerance=1e-7, sp3=sp3,
    )
    assert core.k == pytest.approx(direct.k, abs=1e-6)
    assert np.average(core.power, weights=grid.volumes) == pytest.approx(1.0)


def test_power_on_a_coarse_mesh_keeps_the_total():
    table = _table()
    core = smr_rz.solve(table, 30, 60)
    mesh = smr_rz.power_on_mesh(table, core.power, radius=1.0, half_height=1.0, rings=4, layers=5)
    assert mesh.shape == (5, 4)
    assert mesh.mean(axis=0) @ np.diff(np.linspace(0, 1, 5) ** 2) == pytest.approx(1.0)
    np.testing.assert_allclose(mesh, mesh[::-1], rtol=1e-6)


def test_multigroup_constants_keep_the_balance_of_diffusion():
    table = _table()
    made = openmc_xs.multigroup(table, 1, 0)  # the fuel region
    total, scatter = made["total"], made["scatter"]  # 1/cm, scatter from, to
    np.testing.assert_allclose(total, 1 / (3 * table["diffusion"][:, 1, 0]) / 100)
    removal = total - np.diag(scatter)
    np.testing.assert_allclose(removal, table["removal"][:, 1, 0] / 100)
    np.testing.assert_allclose(made["absorption"], total - scatter.sum(axis=1))
    np.testing.assert_allclose(made["nu_fission"], table["production"][:, 1, 0] / 100)


@pytest.mark.parametrize(("name", "sp3"), [("diffusion", False), ("sp3", True)])
def test_stored_table_reproduces_the_recorded_keff(name, sp3):
    path = Path(__file__).parents[1] / "validation" / "smr_neutronics" / "results.toml"
    recorded = tomllib.loads(path.read_text(encoding="utf-8"))[name]
    core = smr_rz.solve(smr_rz.load_table(), 70, 140, sp3=sp3)
    assert core.k == pytest.approx(recorded["keff"], abs=1e-4)


def test_stored_burnt_salt_table_reproduces_the_recorded_keff():
    """The table of the salt after 30 years, and the salt it was made with."""
    root = Path(__file__).parents[1]
    recorded = tomllib.loads(
        (root / "validation" / "smr_neutronics" / "results_burnt.toml").read_text(encoding="utf-8"))
    salt = tomllib.loads(
        (root / "minor" / "data" / "minor_smr_burnt_salt.toml").read_text(encoding="utf-8"))
    table = smr_rz.load_table("minor_smr_burnt_xs")
    assert float(table["keff"]) == pytest.approx(recorded["continuous_energy"]["keff"], abs=1e-5)
    assert abs(float(table["keff"]) - salt["study_keff"]) < 0.005  # target 1 of step 10e
    assert smr_rz.solve(table, 70, 140).k == pytest.approx(recorded["diffusion"]["keff"], abs=1e-4)


def test_stored_rod_table_reproduces_the_recorded_keff():
    """The fully inserted rod on the graded mesh of rods.py."""
    root = Path(__file__).parents[1]
    recorded = tomllib.loads((root / "validation" / "smr_neutronics" / "rods.toml").read_text(encoding="utf-8"))
    design = tomllib.loads((root / "minor" / "data" / "minor_smr_design.toml").read_text(encoding="utf-8"))
    radius = design["core"]["diameter"]["value"] / 200  # m
    table = smr_rz.load_table("minor_smr_rod_full_xs")
    grid = smr_rz.graded_grid(
        table, 70, 140, radial_surfaces=[recorded["rod_radius_cm"] / 100],
        axial_surfaces=[-radius, 0.0, radius], finest=3e-5,
    )
    assert smr_rz.solve(table, grid=grid).k == pytest.approx(recorded["full"]["diffusion"]["keff"], abs=1e-4)


def test_reduction_refuses_an_unreached_group_on_the_axis():
    result = _Result()
    result.tallies["rates"][0, 0] = 0.0  # nothing inside to take the constants from
    with pytest.raises(ValueError, match="axis"):
        openmc_xs.reduce(result, (1, 1, GROUPS))


def test_transport_correction_stops_at_the_in_group_scattering():
    table = _table()
    table["diffusion"][0, 1, 0] = 1 / (3 * 1.0)  # transport 1.0 1/m below the removal of 1.3
    capped, count = openmc_xs.cap_transport(table)
    assert count == 1
    assert 1 / (3 * capped["diffusion"][0, 1, 0]) == pytest.approx(1.3)
    assert openmc_xs.multigroup(capped, 1, 0)["scatter"][0, 0] == pytest.approx(0.0)
    np.testing.assert_allclose(capped["diffusion"][1], table["diffusion"][1])


@pytest.mark.parametrize("sp3", [False, True])
def test_upscatter_in_the_lower_groups_only_matches_a_dense_solution(sp3):
    """Four groups, the two fastest without upscatter: k against a dense eigenvalue solve."""
    grid = Grid(3, 4, 0.6, 0.8, radial=True)
    d = np.array([0.02, 0.015, 0.012, 0.01])
    removal = np.array([2.0, 3.0, 4.0, 6.0])
    scatter = np.zeros((4, 4))
    scatter[0, 1], scatter[1, 2], scatter[2, 3], scatter[3, 2], scatter[0, 3] = 1.5, 2.0, 3.0, 2.5, 0.1
    production, chi = np.array([0.1, 0.5, 2.0, 8.0]), np.array([0.9, 0.1, 0.0, 0.0])
    cells = grid.nx * grid.ny
    build = diffusion._sp3_operator if sp3 else diffusion._operator
    weights = [1.0, -2.0] if sp3 else [1.0]
    spread = np.ones(grid.shape)
    loss = [[None] * 4 for _ in range(4)]
    source = [[None] * 4 for _ in range(4)]
    for g in range(4):
        for h in range(4):
            same = build(grid, d[g] * spread, removal[g] * spread, "vacuum").toarray()
            coupled = np.block([[a * b * np.eye(cells) for b in weights] for a in weights])
            loss[g][h] = same if g == h else -scatter[h, g] * coupled
            source[g][h] = chi[g] * production[h] * coupled
    values = np.linalg.eigvals(np.linalg.solve(np.block(loss), np.block(source)))
    core = solve_eigen(grid, d, removal, scatter, production, chi, sp3=sp3, tolerance=1e-10)
    assert core.k == pytest.approx(values.real.max(), rel=1e-7)


def test_graded_grid_with_even_edges_is_the_uniform_grid():
    uniform = Grid(5, 6, 1.0, 1.2, radial=True)
    graded = GradedGrid(np.linspace(0, 1.0, 6), np.linspace(0, 1.2, 7), radial=True)
    np.testing.assert_allclose(graded.volumes, uniform.volumes)
    args = ([0.012], [1.0], [[0.0]], [1.1], [1.0])
    for sp3 in (False, True):
        assert solve_eigen(graded, *args, sp3=sp3).k == pytest.approx(
            solve_eigen(uniform, *args, sp3=sp3).k, rel=1e-9
        )


def test_edges_are_refined_toward_a_surface_and_halved():
    edges = refine(np.linspace(0, 40.0, 11), [12.0], finest=0.1)
    widths = np.diff(edges)
    assert edges[0] == 0 and edges[-1] == 40 and 12.0 in edges
    assert widths.min() == pytest.approx(0.1)
    assert widths.max() <= 4.0 + 1e-9
    assert (widths[1:] / widths[:-1]).max() < 2.6
    assert len(halve(edges)) == 2 * len(edges) - 1


def test_graded_grid_converges_for_a_black_rod():
    """One group: a strong absorber on the axis, graded mesh against a much finer uniform one."""

    def k(edges):
        grid = GradedGrid(edges, np.array([0.0, 1.0]), radial=True)
        black = grid.x < 0.1
        d = np.where(black, 2e-4, 0.012)[None, None, :]
        removal = np.where(black, 5000.0, 1.0)[None, None, :]
        production = np.where(black, 0.0, 1.3)[None, None, :]
        return solve_eigen(
            grid, d, removal, [[0.0]], production, [1.0], boundary="reflective", tolerance=1e-10
        ).k

    exact = k(np.linspace(0, 1.0, 20001))
    coarse = np.linspace(0, 1.0, 11)
    assert abs(k(coarse) - exact) > 5e-3
    assert k(refine(coarse, [0.1], finest=2e-4)) == pytest.approx(exact, abs=5e-4)


def test_solver_and_power_take_a_graded_grid():
    table = _table()
    grid = smr_rz.graded_grid(table, 30, 60, radial_surfaces=[0.4], finest=0.01)
    core = smr_rz.solve(table, grid=grid)
    assert core.k == pytest.approx(smr_rz.solve(table, 30, 60).k, abs=2e-3)
    mesh = smr_rz.power_on_mesh(table, core.power, 1.0, 1.0, rings=4, layers=5, grid=grid)
    assert mesh.mean(axis=0) @ np.diff(np.linspace(0, 1, 5) ** 2) == pytest.approx(1.0)


@pytest.mark.parametrize("sp3", [False, True])
def test_no_factorisation_is_larger_than_one_group(sp3, monkeypatch):
    """One LU of the coupled upscatter groups needed 17 GB on the rod study."""
    sizes = []
    real = diffusion.splu

    def recording(matrix):
        sizes.append(matrix.shape[0])
        return real(matrix)

    monkeypatch.setattr(diffusion, "splu", recording)
    grid = GradedGrid(np.linspace(0, 1, 6), np.linspace(0, 1, 5), radial=True)
    scatter = [[0.0, 2.0], [0.5, 0.0]]
    solve_eigen(grid, [0.01, 0.01], [3.0, 2.0], scatter, [0.5, 3.0], [1.0, 0.0], sp3=sp3)
    assert max(sizes) == 20 * (2 if sp3 else 1)


def test_a_cell_across_the_edge_of_the_core_keeps_its_power():
    """Cell means of a power that is even in the core and zero outside, no face on the edge."""
    from minor.neutronics.msre_rz import area_fractions

    table = {"z_edges": np.array([-1.5, 1.5])}
    grid = Grid(8, 12, 1.5, 3.0, radial=True)  # no face at r = 1.0 nor at z = -0.9, 0.9
    radius, half = 1.0, 0.9
    across = area_fractions(grid.x_edges, np.array([0.0, radius]), True)[:, 0]
    along = area_fractions(-1.5 + grid.y_edges, np.array([-half, half]), False)[:, 0]
    mesh = smr_rz.power_on_mesh(table, np.outer(along, across), radius, half, 4, 4, grid=grid)
    np.testing.assert_allclose(mesh, 1.0, rtol=1e-12)
