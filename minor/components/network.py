"""Pipes joined at junctions: flows of an incompressible salt, and what it carries along.

A pipe is cut into equal cells. Its flow is positive from `start` to `end` and may turn round.
Junctions hold no salt; what arrives there is mixed. The flows are combinations of closed loops, so
the junctions balance whatever the loop flows are. Along each loop

    sum(L/A) dm/dt = pump heads - losses(m) - g sum(rho dz).
"""

import math
from dataclasses import dataclass

import numpy as np

from minor.components.pump import Pump
from minor.data.loop import Loss
from minor.thermal.friction import tube_bank

GRAVITY = 9.80665  # m/s^2
LOWEST_REYNOLDS = 1e-3  # only avoids a division by zero
CLOSED = 1e4  # resistance of a check valve against backward flow, over that of its pipe


@dataclass(frozen=True)
class Pipe:
    """`losses` are pairs of the pressure lost at design flow (Pa) and the law it follows (its own
    `head` is not used). `pump` gives the design pressure (Pa) and the pump."""

    name: str
    start: str
    end: str
    length: float  # m
    volume: float  # m^3
    design_flow: float  # kg/s
    rise: float = 0.0  # m gained from start to end
    losses: tuple[tuple[float, Loss], ...] = ()
    pump: tuple[float, Pump] | None = None
    check_valve: bool = False
    cells: int = 10

    def __post_init__(self):
        for key in ("length", "volume", "design_flow"):
            if not 0 < getattr(self, key) < math.inf:
                raise ValueError(f"pipe {self.name}: {key} must be finite and > 0")
        if self.cells < 2:
            raise ValueError(f"pipe {self.name}: needs at least 2 cells, got {self.cells}")
        if self.start == self.end:
            raise ValueError(f"pipe {self.name} starts and ends at {self.start}")


def _loops(pipes, junctions) -> np.ndarray:
    """One column per independent loop: +1 or -1 for the pipes it runs through."""
    parent: dict = {}  # junction -> (pipe index, sign when walked away from the root, junction)
    chords = []

    def root(j):
        path = np.zeros(len(pipes))
        while parent.get(j):
            i, sign, j = parent[j]
            path[i] += sign
        return j, path

    known: set = set()
    for first in junctions:
        if first in known:
            continue
        known.add(first)
        parent[first], queue = None, [first]
        while queue:
            here = queue.pop(0)
            for i, pipe in enumerate(pipes):
                for a, b, sign in ((pipe.start, pipe.end, 1), (pipe.end, pipe.start, -1)):
                    if a == here and b not in known:
                        known.add(b)
                        parent[b] = (i, sign, a)
                        queue.append(b)
    tree = {entry[0] for entry in parent.values() if entry}
    for i, pipe in enumerate(pipes):
        if i not in tree:
            loop = root(pipe.start)[1] - root(pipe.end)[1]
            loop[i] += 1
            chords.append(loop)
    basis = np.array(chords).reshape(len(chords), len(pipes)).T
    for i, pipe in enumerate(pipes):
        if not basis[i].any():
            raise ValueError(f"pipe {pipe.name} is not part of a closed loop")
    return basis


class Network:
    def __init__(self, pipes, salt, reference: float):
        """`reference` (K) sets the density of the cells and the viscosity of the design point."""
        self.pipes, self.salt = tuple(pipes), salt
        names = [p.name for p in self.pipes]
        if len(set(names)) != len(names):
            raise ValueError(f"pipes named twice: {sorted({n for n in names if names.count(n) > 1})}")
        self.junctions = list(dict.fromkeys(j for p in self.pipes for j in (p.start, p.end)))
        self.basis = _loops(self.pipes, self.junctions)
        self.design = np.array([p.design_flow for p in self.pipes])
        rises = np.array([p.rise for p in self.pipes])
        gaps = np.abs(self.basis.T @ rises)
        if np.any(gaps > 1e-6):
            raise ValueError(f"the heights round a loop must add to 0 m, got {gaps.max():.3g}")

        counts = np.array([p.cells for p in self.pipes])
        ends = np.cumsum(counts)
        self.cells = {p.name: slice(e - c, e) for p, e, c in zip(self.pipes, ends, counts, strict=True)}
        self.size = int(ends[-1])
        self.pipe_of = np.repeat(np.arange(len(self.pipes)), counts)
        self.first, self.last = ends - counts, ends - 1
        self.counts = counts
        self.volumes = np.repeat([p.volume / p.cells for p in self.pipes], counts)
        density = salt.density(reference)
        self.cell_mass = density * self.volumes
        self.rise = np.repeat(rises / counts, counts)
        inertance = np.array([p.length**2 / p.volume for p in self.pipes])
        self.inertia = self.basis.T @ (inertance[:, None] * self.basis)

        self.viscosity = salt.viscosity(reference)
        flat = [(i, drop, loss) for i, p in enumerate(self.pipes) for drop, loss in p.losses]
        self.loss_pipe = np.array([i for i, _, _ in flat], dtype=int)
        self.loss_drop = np.array([d for _, d, _ in flat])
        self.loss_law = np.array([loss.law for _, _, loss in flat])
        self.loss_reynolds = np.array([max(loss.reynolds, 1.0) for _, _, loss in flat])
        self.loss_pitch = [loss.pitch_ratio for _, _, loss in flat]
        self.loss_factor = self._factors(self.loss_reynolds)
        self.check = np.array([p.check_valve for p in self.pipes])
        self.pumps = [i for i, p in enumerate(self.pipes) if p.pump]
        start = np.array([self.junctions.index(p.start) for p in self.pipes])
        end = np.array([self.junctions.index(p.end) for p in self.pipes])
        self.start, self.end = start, end
        # cells behind and ahead for forward flow; at the ends the junction, stored after the cells
        cell = np.arange(self.size)
        self.before, self.after = cell - 1, cell + 1
        self.before[self.first] = self.size + start
        self.after[self.last] = self.size + end

    # --- flow ---

    def flows(self, loop_flows) -> np.ndarray:
        return self.basis @ np.asarray(loop_flows)

    @property
    def design_loops(self) -> np.ndarray:
        found, *_ = np.linalg.lstsq(self.basis, self.design, rcond=None)
        if np.max(np.abs(self.basis @ found - self.design)) > 1e-9 * self.design.max():
            raise ValueError("the design flows do not balance at the junctions")
        return found

    def _factors(self, reynolds):
        out = np.ones(len(reynolds))
        pipe = self.loss_law == "pipe"
        out[pipe] = np.maximum(64 / reynolds[pipe], 0.3164 / reynolds[pipe] ** 0.25)
        for i in np.flatnonzero(self.loss_law == "tube_bank"):
            out[i] = tube_bank(reynolds[i], self.loss_pitch[i])
        return out

    def losses(self, flows, temperatures, openings=None) -> np.ndarray:
        """Pressure lost in each pipe, Pa, with the sign of the flow."""
        share = flows / self.design
        mean = np.add.reduceat(temperatures, self.first) / self.counts
        thinner = self.viscosity / self.salt.viscosity(mean)
        reynolds = np.maximum(
            self.loss_reynolds * np.abs(share[self.loss_pipe]) * thinner[self.loss_pipe],
            LOWEST_REYNOLDS)
        drops = self.loss_drop * self._factors(reynolds) / self.loss_factor
        total = np.bincount(self.loss_pipe, drops, len(self.pipes))
        shut = np.where(self.check & (share < 0), CLOSED, 1.0)
        if openings:
            for name, opening in openings.items():
                shut[[p.name for p in self.pipes].index(name)] /= max(opening, 1e-3) ** 2
        return shut * total * share * np.abs(share)

    def pump_pressure(self, flows, speeds) -> np.ndarray:
        out = np.zeros(len(self.pipes))
        for i, speed in zip(self.pumps, speeds, strict=True):
            pressure, pump = self.pipes[i].pump
            out[i] = pressure * pump.head(float(speed), flows[i] / self.design[i])
        return out

    def buoyancy(self, temperatures) -> np.ndarray:
        """Per pipe, Pa: positive helps the flow from start to end."""
        return -GRAVITY * np.add.reduceat(self.salt.density(temperatures) * self.rise, self.first)

    def advance_flow(self, loop_flows, temperatures, speeds, dt, openings=None) -> np.ndarray:
        """Loop flows after `dt`, losses and heads at the new flow."""
        old = np.asarray(loop_flows, dtype=float)
        lift = self.buoyancy(temperatures)
        scale = np.abs(self.design_loops).max()
        step = 1e-5 * self.design

        def push(flows):
            return self.pump_pressure(flows, speeds) - self.losses(flows, temperatures, openings) + lift

        new = old.copy()
        for attempt in range(60):
            flows = self.flows(new)
            here = push(flows)
            residual = self.inertia @ (new - old) / dt - self.basis.T @ here
            slope = (push(flows + step) - push(flows - step)) / (2 * step)
            if attempt < 20:  # safe from afar; near the solution a pump with rising head needs its own slope
                slope = np.minimum(slope, 0.0)
            jacobian = self.inertia / dt - self.basis.T @ (slope[:, None] * self.basis)
            change = np.linalg.solve(jacobian, -residual)
            new = new + change
            if np.max(np.abs(change)) <= 1e-12 * scale:
                return new
        if np.max(np.abs(change)) <= 1e-6 * scale:
            return new
        raise RuntimeError(f"the flow did not converge, last change {np.max(np.abs(change)):.3g} kg/s")

    def steady_flow(self, temperatures, speeds, openings=None, start=None) -> np.ndarray:
        """Loop flows at which nothing accelerates."""
        loops = self.design_loops if start is None else np.asarray(start, dtype=float)
        for dt in (*np.geomspace(1, 1e6, 13), *[1e9] * 20):
            new = self.advance_flow(loops, temperatures, speeds, dt, openings)
            moved, loops = np.max(np.abs(new - loops)), new
            if dt == 1e9 and moved <= 1e-10 * self.design.max():
                return loops
        raise RuntimeError("no steady flow found")

    # --- what the salt carries ---

    def _directed(self, flows):
        """Neighbours along the flow, and the shares with which a junction mixes what arrives."""
        forward = flows >= 0
        along = forward[self.pipe_of]
        behind = np.where(along, self.before, self.after)
        ahead = np.where(along, self.after, self.before)
        size, count = self.size, len(self.junctions)
        mixes = []
        for cells, junction in ((np.where(forward, self.last, self.first),
                                 np.where(forward, self.end, self.start)),
                                (np.where(forward, self.first, self.last),
                                 np.where(forward, self.start, self.end))):
            share = np.zeros((count, size))
            np.add.at(share, (junction, cells), np.abs(flows))
            total = share.sum(axis=1, keepdims=True)
            mixes.append(share / np.where(total > 0, total, 1))
        return behind, ahead, *mixes

    def transport(self, values, flows) -> np.ndarray:
        """d(values)/dt by the flow, second order in space; the last axis runs over the cells."""
        behind, ahead, arriving, leaving = self._directed(flows)

        def joined(at_junctions):
            return np.concatenate([values, at_junctions], axis=-1)

        back = values - joined(values @ arriving.T)[..., behind]
        front = joined(values @ leaving.T)[..., ahead] - values
        product, squares = back * front, back**2 + front**2
        slope = product * (back + front) / np.where(squares > 0, squares, 1)  # van Albada
        face = values + 0.5 * np.where(product > 0, slope, 0.0)
        entering = np.concatenate([face, face @ arriving.T], axis=-1)[..., behind]
        return np.abs(flows)[self.pipe_of] / self.cell_mass * (entering - face)

    def matrix(self, flows) -> np.ndarray:
        """`transport` to first order as a matrix."""
        behind, _, arriving, _ = self._directed(flows)
        entering = np.concatenate([np.eye(self.size), arriving])[behind]
        rate = np.abs(flows)[self.pipe_of] / self.cell_mass
        return rate[:, None] * (entering - np.eye(self.size))

    def travel_rate(self, flows) -> float:
        """Cells per second where the salt is fastest."""
        return float(np.max(np.abs(flows)[self.pipe_of] / self.cell_mass))
