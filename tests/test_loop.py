import numpy as np
import pytest

from minor.components.loop import loop_mesh, march, steady
from minor.data.loop import load_loop, parse_loop


@pytest.mark.parametrize("rate, time", [(0.0, 5.0), (8.0, 0.3), (8.0, 31.0), (2000.0, 0.2)])
def test_transport_conserves_and_stays_bounded(rate, time):
    x = np.r_[np.ones(20), np.zeros(80)]
    y = march(x, rate, time)
    assert y.sum() == pytest.approx(20) and y.min() >= -1e-12 and y.max() <= 1 + 1e-12


def test_transport_moves_a_smooth_wave_with_the_flow():
    x = np.sin(2 * np.pi * np.arange(100) / 100)
    np.testing.assert_allclose(march(x, 10.0, 2.5), np.roll(x, 25), atol=0.01)


def test_several_quantities_move_together():
    x = np.vstack([np.arange(10.0), np.arange(10.0) ** 2])
    np.testing.assert_allclose(march(x, 5.0, 0.5)[1], march(x[1], 5.0, 0.5))


def uniform_core_source(cells, decay, rate=8.0):
    """Steady precursors: computed, and from the closed form of advection with decay."""
    core = cells // 4
    source = np.zeros(cells)
    source[:core] = 1.0
    core_time, loop_time = core / rate, (cells - core) / rate
    out = (1 - np.exp(-decay * core_time)) / (1 - np.exp(-decay * (cells / rate))) / decay
    inlet = out * np.exp(-decay * loop_time)
    t = (np.arange(core) + 0.5) / rate
    exact = (1 - np.exp(-decay * t)) / decay + inlet * np.exp(-decay * t)
    return steady(source, np.full(cells, decay), rate)[:core], exact


@pytest.mark.parametrize("decay", [0.0124, 0.3, 3.0])
def test_steady_transport_with_decay_matches_the_closed_form(decay):
    errors = []
    for cells in (200, 400):
        computed, exact = uniform_core_source(cells, decay, rate=8.0 * cells / 200)
        errors.append(np.abs(computed - exact).sum() / exact.sum())
    assert errors[0] < 0.01 and errors[1] < errors[0]


def test_marching_from_the_steady_state_stays_there():
    source = np.r_[np.ones(50), np.zeros(150)]
    decay = np.full(200, 0.3)
    start = steady(source, decay, 8.0)
    np.testing.assert_allclose(march(start, 8.0, 3.0, source, decay), start, rtol=1e-9)


@pytest.mark.parametrize("rate", [-1.0, float("nan"), float("inf")])
def test_bad_rate_is_rejected(rate):
    with pytest.raises(ValueError):
        march(np.ones(4), rate, 1.0)


def test_loop_volumes_and_time_match_the_benchmark():
    loop = load_loop("msre")
    mesh, parts = loop_mesh(loop, 200)
    assert mesh.volumes.sum() == pytest.approx(1.9057, rel=0.02)
    assert mesh.volumes[parts["core"]].sum() == pytest.approx(0.7086, rel=0.03)
    assert np.ptp(mesh.volumes) == 0
    assert list(parts)[0] == "core" and parts["core"].start == 0
    assert sum(s.stop - s.start for s in parts.values()) == mesh.volumes.size
    # 1200 gpm
    assert mesh.volumes.sum() / 0.075708 == pytest.approx(25.2, rel=0.01)


def test_fission_fractions_add_to_one():
    parts = {part.name: part.fission_fraction for part in load_loop("msre").parts}
    assert parts["core"] == 0.891 and sum(parts.values()) == pytest.approx(1)


def test_loop_data_without_a_listed_source_is_rejected():
    text = 'name = "x"\n[sources]\nA = "a"\n[[parts]]\nname = "core"\nlength_m = 1.0\nvolume_m3 = 1.0\n'
    with pytest.raises(ValueError, match="missing"):
        parse_loop(text)
    with pytest.raises(ValueError, match="volume_m3"):
        parse_loop(text.replace("volume_m3 = 1.0", "volume_m3 = -1.0") + 'uncertainty = "not_reported"\nsource = "A"\n')
