import numpy as np
import pytest

from minor.components.network import GRAVITY, Network, Pipe
from minor.components.pump import Pump, load_pump
from minor.data.loop import Loss
from minor.data.salt import load_salt

SALT, T = load_salt("msre_fuel"), 900.0
CONSTANT = Loss("bends", 1.0, "constant", "test")
FRICTION = Loss("wall", 1.0, "pipe", "test", reynolds=1e5)


def two_loops(check=False, pump=None):
    """A core and two equal loops, each with a pump."""
    pump = pump or load_pump("msre_fuel")[0]
    pipes = [Pipe("core", "low", "high", 4.0, 10.0, 200.0, rise=4.0, losses=((1e3, CONSTANT),))]
    for n in "ab":
        pipes += [
            Pipe(f"hot_{n}", "high", f"top_{n}", 8.0, 0.4, 100.0, rise=6.0,
                 losses=((5e4, FRICTION),), pump=(3e5, pump), check_valve=check),
            Pipe(f"tubes_{n}", f"top_{n}", "low", 9.0, 1.0, 100.0, rise=-10.0,
                 losses=((2.49e5, FRICTION),)),
        ]
    return Network(pipes, SALT, T)


def test_junctions_balance_and_equal_loops_share():
    net = two_loops()
    flows = net.flows(net.steady_flow(np.full(net.size, T), [1.0, 1.0]))
    out = np.zeros(len(net.junctions))
    np.add.at(out, net.start, flows)
    np.add.at(out, net.end, -flows)
    assert np.max(np.abs(out)) < 1e-12 * 200
    assert flows[1] == pytest.approx(flows[3], rel=1e-10)
    # fig. 5.24 is 1.0064 at the design point, and the losses add to the pump pressure
    assert flows[0] == pytest.approx(200, rel=5e-3)


def test_one_loop_by_hand():
    pipes = [Pipe("up", "a", "b", 5.0, 0.5, 10.0, rise=5.0, losses=((2000.0, CONSTANT),)),
             Pipe("down", "b", "a", 5.0, 0.5, 10.0, rise=-5.0)]
    net = Network(pipes, SALT, T)
    warm = np.where(net.rise > 0, 950.0, 850.0)
    push = GRAVITY * 5 * (SALT.density(850.0) - SALT.density(950.0))
    flow = net.flows(net.steady_flow(warm, []))[0]
    assert flow == pytest.approx(10 * (push / 2000) ** 0.5, rel=1e-9)
    assert net.flows(net.steady_flow(warm[::-1], []))[0] == pytest.approx(-flow, rel=1e-9)


@pytest.mark.parametrize("check", [False, True])
def test_salt_runs_backwards_through_the_loop_of_a_stopped_pump(check):
    net = two_loops(check)
    flows = net.flows(net.steady_flow(np.full(net.size, T), [1.0, 0.0]))
    assert flows[1] > 100  # the running pump finds less resistance
    assert flows[3] < 0
    assert (abs(flows[3]) < 0.5) == check
    assert flows[0] == pytest.approx(flows[1] + flows[3])


def test_coastdown_of_the_flow_does_not_depend_on_the_step():
    found = []
    for dt in (0.1, 0.05):
        net, speeds = two_loops(), np.ones(2)
        loops = net.steady_flow(np.full(net.size, T), speeds)
        pump = Pump(coast_time=5.0)
        for _ in range(round(10 / dt)):
            speeds = np.array([pump.coast(s, dt) for s in speeds])
            loops = net.advance_flow(loops, np.full(net.size, T), speeds, dt)
        found.append(net.flows(loops)[0])
    assert 0 < found[0] < 100
    assert found[0] == pytest.approx(found[1], rel=0.01)


def test_a_valve_throttles():
    net = two_loops()
    flat = np.full(net.size, T)
    flows = net.flows(net.steady_flow(flat, [1, 1], openings={"tubes_b": 0.2}))
    assert flows[3] < 0.5 * flows[1]


def test_descriptions_that_do_not_close_are_refused():
    up = Pipe("up", "a", "b", 5.0, 0.5, 10.0, rise=5.0)
    with pytest.raises(ValueError, match="stub is not part of a closed loop"):
        Network([up, Pipe("down", "b", "a", 5.0, 0.5, 10.0, rise=-5.0),
                 Pipe("stub", "b", "c", 1.0, 0.1, 1.0)], SALT, T)
    with pytest.raises(ValueError, match="heights"):
        Network([up, Pipe("down", "b", "a", 5.0, 0.5, 10.0, rise=-4.0)], SALT, T)
    with pytest.raises(ValueError, match="twice"):
        Network([up, up], SALT, T)


def test_transport_follows_the_flow_and_keeps_what_it_carries():
    net = two_loops()
    rng = np.random.default_rng(1)
    values = rng.random((3, net.size))
    for speeds in ([1.0, 1.0], [1.0, 0.0]):  # the second with one loop backwards
        flows = net.flows(net.steady_flow(np.full(net.size, T), speeds))
        change = net.transport(values, flows)
        assert np.max(np.abs(change @ net.cell_mass)) < 1e-10 * np.abs(flows).max()
        assert np.max(np.abs(net.transport(np.full(net.size, 7.0), flows))) < 1e-12
    step = np.zeros(net.size)
    step[net.cells["tubes_b"].stop - 1] = 1.0  # next to the junction below the core
    moved = net.transport(step, flows)  # backwards: up the tubes, not into the core
    assert moved[net.cells["tubes_b"].stop - 2] > 0
    assert moved[net.cells["core"].start] == 0
