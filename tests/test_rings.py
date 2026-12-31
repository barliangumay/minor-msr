"""Rings of channels between two plenums."""

import math

import numpy as np

from minor.data.salt import load_salt
from minor.design.rings import collected, spread

EDGES = np.linspace(0, 2.3, 401)
RADIUS = (EDGES[1:] + EDGES[:-1]) / 2
AREA = math.pi * np.diff(EDGES**2)


def test_even_inflow_gives_the_pressure_of_the_momentum_balance():
    speed, height, density = 0.037, 0.2, 2200.0
    found = collected(RADIUS, EDGES, speed * AREA, height, density, 0.2, 0.0)
    # u = w (R^2 - r^2) / (2 r h); p(r) = -integral of (1/r) d(r rho u^2)/dr
    a, whole = density * (speed / 2 / height) ** 2, 2.3
    x = np.linspace(0.5, whole, 200001)
    u = (whole**2 - x**2) / x
    slope = np.gradient(x * u**2, x) / x
    want = a * np.sum((slope[1:] + slope[:-1]) / 2 * np.diff(x))
    assert abs(np.interp(0.5, RADIUS, found) - want) < 0.02 * abs(want)
    assert want < 0
    assert found[0] < found[-1]


def test_nothing_uneven_gives_even_flow():
    salt = load_salt("msre_fuel")
    row = spread(EDGES, np.ones(400), 0.6, 2565.0, np.zeros(400), salt, 838.7, 101.1, 4.585, None, 0.2)
    assert np.allclose(row["flow"], 1.0, atol=1e-5)
    assert np.allclose(row["outlet"], 838.7 + 101.1, atol=1e-2)


def test_weight_sends_salt_to_the_hot_channels_and_the_riser_draws_from_the_middle():
    salt = load_salt("msre_fuel")
    power = 1.5 - (RADIUS / 2.3) ** 2
    power /= np.average(power, weights=AREA)
    even = spread(EDGES, power, 0.6, 2565.0, np.zeros(400), salt, 838.7, 101.1, 4.585, None, 0.2)
    assert even["flow"][0] > 1.1 > 1.0 > even["flow"][-1]
    drawn = spread(EDGES, power, 0.6, 2565.0, np.zeros(400), salt, 838.7, 101.1, 4.585, 0.2, 0.2, weight=False)
    assert drawn["flow"][0] > 1.5 and drawn["flow"][-1] < 1.0
    assert abs(np.average(drawn["flow"], weights=AREA) - 1) < 1e-9


def test_the_mesh_over_the_core_opens_only_into_the_riser(tmp_path):
    from minor.adapters.openfoam_outlet import OutletPlenum, mesh, write_outlet_case

    shape = OutletPlenum(core_radius=2.3, height=0.2, riser=0.2, length=1.0, channels=0.02)
    text = mesh(shape, 0.02)
    assert text.count("hex (") == 5 and text.count(") core (") == 2
    patch = lambda name: next(line for line in text.splitlines() if line.strip().startswith(name + " {"))  # noqa: E731
    faces = lambda name: patch(name).split("faces (")[1].count("(")  # noqa: E731
    assert (faces("inlet"), faces("outlet"), faces("walls"), faces("axis")) == (2, 1, 4, 3)
    write_outlet_case(tmp_path, shape, 0.6, 2200.0, 0.008, 2565.0, 0.02)
    assert f"{0.6 / math.pi / 0.04:.8e}" in (tmp_path / "0" / "U").read_text()
