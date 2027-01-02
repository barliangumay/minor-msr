import math
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from minor.design.integral import load_choices
from minor.design.pipe_hole import Concrete, Hole

HOLE = Hole(pipe=0.15, insulation=0.03, insulates=0.1, length=2.0, radius=1.0, conducts=2.5, holds=3.15e6)


def test_more_tubes_take_more_heat_and_leave_a_smaller_hot_place():
    (four, hot), (eight, less) = (replace(HOLE, tubes=n).to_water() for n in (4, 8))
    assert eight > 2 * four  # each one also has a shorter way to go
    assert less < hot / 4


def test_the_plane_solution_against_cells_in_the_plane():
    """Four tubes, heat given evenly at the hole: the closed solution against a plain count of heat in a sector of 45 degrees."""
    hole = replace(HOLE, tubes=4, film=1e12, steel=1e12)
    n, a, ring, k = 4, hole.hole, hole.hole + hole.circle, hole.conducts
    across, round_ = 240, 200
    edges = np.geomspace(a, 1.0, across + 1)
    middle = np.sqrt(edges[1:] * edges[:-1])
    angle = (np.arange(round_) + 0.5) * math.pi / n / round_
    r, t = np.meshgrid(middle, angle, indexing="ij")
    water = np.hypot(r * np.cos(t) - ring, r * np.sin(t)) < hole.tube
    wide = math.pi / n / round_
    out = k * wide / np.log(middle[1] / middle[0]) * np.ones((across - 1, round_))
    side = k * np.log(edges[1] / edges[0]) / wide * np.ones((across, round_ - 1))
    main, right = np.zeros(r.shape), np.zeros(r.shape)
    main[:-1] += out
    main[1:] += out
    main[:, :-1] += side
    main[:, 1:] += side
    main[water] += 1e9
    right[0] = 1000.0 / 2 / n / round_  # 1000 W/m in all
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve

    flat = np.concatenate([side, np.zeros((across, 1))], axis=1).ravel()[:-1]
    matrix = diags([main.ravel(), -flat, -flat, -out.ravel(), -out.ravel()], [0, 1, -1, round_, -round_], format="csc")
    field = spsolve(matrix, right.ravel()).reshape(r.shape)
    to_water, more = hole.to_water()
    assert field[-1].mean() == pytest.approx(1000 / to_water, rel=0.03)
    assert field[0].max() - field[0].mean() == pytest.approx(1000 * more, rel=0.03)


def test_heat_balance_and_warming_without_water():
    cooled, dry = (Concrete(replace(HOLE, tubes=n), 866.5, (316.0, 313.0), 308.0, 5.0) for n in (8, 0))
    field = cooled.steady()
    given, taken = cooled.heat(field)
    assert 0.8 * given < taken < given
    times, seen = dry.warm_up(field, 40 * 86400.0 * 30, 86400.0 * 10)
    assert np.all(np.diff(seen[1:]) > -1e-6)
    assert seen[-1] == pytest.approx(dry.edge(dry.steady()).max(), abs=1.0)


def test_the_design_takes_what_the_rule_gives_and_stands_several_faults_at_once():
    study = tomllib.loads((Path(__file__).parents[1] / "studies/minor_smr_integral/pipe_heat.toml").read_text(encoding="utf-8"))
    openings = load_choices()["openings"]
    assert study["rule"] == {"insulation": "microporous", "tubes": openings["pipe_tubes"]}
    worst = study[f"microporous_{openings['pipe_tubes']}_tubes"]["both_and_poor_concrete"]
    assert worst["hole"] < study["limits"]["hole"] and worst["far"] < study["limits"]["far"]
