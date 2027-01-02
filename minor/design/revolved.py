"""Bodies of revolution by finite elements: heat, elastic stress, and creep with the law of `creep.py`.

Cells with eight nodes in the plane of radius r and height z, four points of integration each. A mesh is joined from blocks;
a block is a strip of `along` cells by `through` cells. Stress at a section is that of one column of cells through the metal.
SI units, K. Order of stress and strain: r, z, round the axis, shear rz.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from minor.design.creep import HOUR, POISSON, CreepLaw

_G = 1 / np.sqrt(3)
_POINTS = np.array([(-_G, -_G), (_G, -_G), (-_G, _G), (_G, _G)])  # first along, then through
_CORNERS = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)
_LINE = np.array([-np.sqrt(0.6), 0, np.sqrt(0.6)]), np.array([5, 8, 5]) / 9


def _shape(a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Shape functions of a cell and their slopes in its own coordinates."""
    n, d = np.zeros(8), np.zeros((2, 8))
    for i, (x, y) in enumerate(_CORNERS):
        n[i] = (1 + x * a) * (1 + y * b) * (x * a + y * b - 1) / 4
        d[0, i] = x * (1 + y * b) * (2 * x * a + y * b) / 4
        d[1, i] = y * (1 + x * a) * (x * a + 2 * y * b) / 4
    for i, (x, y) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0)), start=4):
        if x == 0:
            n[i], d[0, i], d[1, i] = (1 - a * a) * (1 + y * b) / 2, -a * (1 + y * b), (1 - a * a) * y / 2
        else:
            n[i], d[0, i], d[1, i] = (1 + x * a) * (1 - b * b) / 2, x * (1 - b * b) / 2, -b * (1 + x * a)
    return n, d


class Mesh:
    def __init__(self):
        self.nodes, self.cells, self.sections, self._known = [], [], [], {}

    def _node(self, place) -> int:
        key = tuple(np.round(np.asarray(place) * 1e6).astype(int))
        if key not in self._known:
            self._known[key] = len(self.nodes)
            self.nodes.append(place)
        return self._known[key]

    def block(self, place, along: np.ndarray, through, name: str) -> dict[str, np.ndarray]:
        """`place(u, v)` gives (r, z); u goes over the edges `along`, v from 0 to 1.
        `through`: number of equal cells, or their edges. Returns the sides as rows of three nodes."""
        us = np.sort(np.concatenate([along, (along[1:] + along[:-1]) / 2]))
        cuts = np.linspace(0, 1, through + 1) if np.isscalar(through) else np.asarray(through, float)
        through = len(cuts) - 1
        vs = np.sort(np.concatenate([cuts, (cuts[1:] + cuts[:-1]) / 2]))
        at = {(i, j): self._node(place(u, v)) for i, u in enumerate(us) for j, v in enumerate(vs) if i % 2 == 0 or j % 2 == 0}
        for i in range(0, len(us) - 1, 2):
            column = []
            for j in range(0, 2 * through, 2):
                column.append(len(self.cells))
                self.cells.append([at[i + a, j + b] for a, b in ((0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1))])
            self.sections.append((name, (us[i] + us[i + 2]) / 2, column))
        side = lambda line: np.array([line[k : k + 3] for k in range(0, len(line) - 1, 2)])  # noqa: E731
        m, n = len(us), len(vs)
        return {"inner": side([at[i, 0] for i in range(m)]), "outer": side([at[i, n - 1] for i in range(m)]),
                "start": side([at[0, j] for j in range(n)]), "end": side([at[m - 1, j] for j in range(n)])}


@dataclass
class State:
    """Stress at a section: mean through the metal, bending at its faces, and the largest difference of principal stresses."""

    mean: np.ndarray  # sections x 4
    bending: np.ndarray


def intensity(stress: np.ndarray) -> np.ndarray:
    """Largest difference of two principal stresses; the last axis holds r, z, round, shear."""
    r, z, t, s = np.moveaxis(np.asarray(stress), -1, 0)
    centre, radius = (r + z) / 2, np.hypot((r - z) / 2, s)
    return np.maximum(2 * radius, np.maximum(np.abs(centre + radius - t), np.abs(centre - radius - t)))


def mises(stress: np.ndarray) -> np.ndarray:
    r, z, t, s = np.moveaxis(np.asarray(stress), -1, 0)
    return np.sqrt(((r - z) ** 2 + (z - t) ** 2 + (t - r) ** 2) / 2 + 3 * s**2)


class Body:
    def __init__(self, mesh: Mesh):
        self.x, self.cells = np.array(mesh.nodes), np.array(mesh.cells)
        self.names = np.array([n for n, _, _ in mesh.sections])
        self.along = np.array([u for _, u, _ in mesh.sections])
        count, size = len(self.cells), len(self.x)
        corners = self.x[self.cells]
        self.n = np.array([_shape(*p)[0] for p in _POINTS])
        slopes = np.array([_shape(*p)[1] for p in _POINTS])
        jacobian = np.einsum("pdn,cnx->cpdx", slopes, corners)
        self.grad = np.einsum("cpxd,pdn->cpxn", np.linalg.inv(jacobian), slopes)
        self.at = np.einsum("pn,cnx->cpx", self.n, corners)
        self.volume = 2 * np.pi * self.at[..., 0] * np.abs(np.linalg.det(jacobian))
        self.b = np.zeros((count, 4, 4, 16))
        self.b[:, :, 0, 0::2], self.b[:, :, 1, 1::2] = self.grad[:, :, 0], self.grad[:, :, 1]
        self.b[:, :, 2, 0::2] = self.n[None] / self.at[..., 0, None]
        self.b[:, :, 3, 0::2], self.b[:, :, 3, 1::2] = self.grad[:, :, 1], self.grad[:, :, 0]
        self.free = np.stack([2 * self.cells, 2 * self.cells + 1], axis=2).reshape(count, 16)
        self.size = size
        self._sections([c for _, _, c in mesh.sections])

    def _sections(self, columns):
        """Places of the points through each column, and the weights that give mean and bending."""
        self.column, self.part, self.lever = [], [], []
        self.thick, self.centre = [], []
        for column in columns:
            ends = self.x[self.cells[column[0]][4]], self.x[self.cells[column[-1]][6]]
            thick = np.linalg.norm(ends[1] - ends[0])
            way = (ends[1] - ends[0]) / thick
            inner = (self.at[column][:, :2].mean(axis=1) - ends[0]) @ way
            outer = (self.at[column][:, 2:].mean(axis=1) - ends[0]) @ way
            lengths = np.array([np.linalg.norm(self.x[self.cells[c][6]] - self.x[self.cells[c][4]]) for c in column])
            places = np.stack([inner, outer], axis=1)
            share = np.repeat(lengths[:, None] / 2, 2, axis=1)
            share /= share.sum()
            lever = places - (places * share).sum()
            self.column.append(column), self.part.append(share)
            # straight line by least squares, taken at the face
            self.lever.append(share * lever / (share * lever**2).sum() * thick / 2)
            self.thick.append(thick), self.centre.append((ends[0] + ends[1]) / 2)
        self.thick, self.centre = np.array(self.thick), np.array(self.centre)

    def section(self, field: np.ndarray) -> State:
        """`field`: cells x 4 points x 4."""
        mean, bending = np.zeros((len(self.column), 4)), np.zeros((len(self.column), 4))
        for i, (column, share, lever) in enumerate(zip(self.column, self.part, self.lever, strict=True)):
            both = np.stack([field[column][:, :2].mean(axis=1), field[column][:, 2:].mean(axis=1)], axis=1)
            mean[i], bending[i] = np.einsum("cp,cpk->k", share, both), np.einsum("cp,cpk->k", lever, both)
        return State(mean, bending)

    def of_sections(self, values: np.ndarray, how=np.max) -> np.ndarray:
        return np.array([how(values[c]) for c in self.column])

    # heat

    def _scalar(self, each: np.ndarray):
        rows, cols = np.repeat(self.cells, 8, axis=1), np.tile(self.cells, (1, 8))
        return coo_matrix((each.reshape(len(each), -1).ravel(), (rows.ravel(), cols.ravel())), shape=(self.size, self.size)).tocsc()

    def _edge(self, sides: np.ndarray):
        """Places, areas and shape functions at three points of each edge."""
        for s, w in zip(*_LINE, strict=True):
            n = np.array([s * (s - 1) / 2, 1 - s * s, s * (s + 1) / 2])
            d = np.array([s - 0.5, -2 * s, s + 0.5])
            place, tangent = np.einsum("n,enx->ex", n, self.x[sides]), np.einsum("n,enx->ex", d, self.x[sides])
            yield n, place, tangent, 2 * np.pi * place[:, 0] * w

    def heat(self, conducts, films: list, fluxes: list, source=None) -> tuple:
        """Matrix and load. `films`: (sides, W/(m^2 K), K as number or function of r, z); `fluxes`: (sides, W/m^2 inwards)."""
        matrix = self._scalar(np.einsum("cp,cpxn,cpxm->cnm", self.volume * conducts, self.grad, self.grad)).tolil().tocsc()
        load, rows, cols, values = np.zeros(self.size), [], [], []
        for sides, film, other in films:
            for n, place, tangent, turn in self._edge(sides):
                area = turn * np.linalg.norm(tangent, axis=1) * film
                seen = other(place[:, 0], place[:, 1]) if callable(other) else other
                np.add.at(load, sides, (area * seen)[:, None] * n)
                rows.append(np.repeat(sides, 3, axis=1).ravel()), cols.append(np.tile(sides, (1, 3)).ravel())
                values.append((area[:, None, None] * np.outer(n, n)[None]).ravel())
        if rows:
            matrix = matrix + coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=matrix.shape).tocsc()
        for sides, flux in fluxes:
            for n, _, tangent, turn in self._edge(sides):
                np.add.at(load, sides, (turn * np.linalg.norm(tangent, axis=1) * flux)[:, None] * n)
        if source is not None:
            np.add.at(load, self.cells, np.einsum("cp,pn->cn", self.volume * source, self.n))
        return matrix, load

    def stores(self, capacity: float):
        return self._scalar(np.einsum("cp,pn,pm->cnm", self.volume * capacity, self.n, self.n))

    def at_points(self, nodal: np.ndarray) -> np.ndarray:
        return nodal[self.cells] @ self.n.T

    # stress

    def stiffen(self, modulus, held: list[tuple[int, int]], slide: list[tuple[int, np.ndarray]] = ()):
        """`held`: (node, 0 for r or 1 for z) that cannot move; `slide`: (node, direction) in which it cannot move."""
        unit = np.array([[1 - POISSON, POISSON, POISSON, 0], [POISSON, 1 - POISSON, POISSON, 0], [POISSON, POISSON, 1 - POISSON, 0], [0, 0, 0, 0.5 - POISSON]])
        self.d = np.asarray(modulus * np.ones(self.volume.shape))[..., None, None] * unit / (1 + POISSON) / (1 - 2 * POISSON)
        self.db = self.d @ self.b * self.volume[..., None, None]
        each = np.einsum("cpkn,cpkm->cnm", self.b, self.db)
        rows, cols = np.repeat(self.free, 16, axis=1), np.tile(self.free, (1, 16))
        matrix = coo_matrix((each.ravel(), (rows.ravel(), cols.ravel())), shape=(2 * self.size,) * 2).tocsc()
        spring = 1e6 * abs(matrix.diagonal()).max()
        push = np.zeros(2 * self.size)
        for node, way in held:
            push[2 * node + way] = spring
        matrix = matrix + diags(push, format="csc")
        for node, way in slide:
            pair = [2 * node, 2 * node + 1]
            matrix = matrix + coo_matrix((spring * np.outer(way, way).ravel(), (np.repeat(pair, 2), np.tile(pair, 2))), shape=matrix.shape).tocsc()
        self.solve = splu(matrix).solve

    def pressure(self, sides: np.ndarray, value, inside: np.ndarray) -> np.ndarray:
        """Forces of a pressure that pushes away from the point `inside`, a place on its own side of the metal."""
        load = np.zeros(2 * self.size)
        for n, place, tangent, turn in self._edge(sides):
            normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
            normal *= np.sign(np.einsum("ex,ex->e", normal, place - inside))[:, None]
            seen = value(place[:, 0], place[:, 1]) if callable(value) else value
            force = (turn * seen)[:, None] * normal if np.ndim(seen) else turn[:, None] * seen * normal
            for way in (0, 1):
                np.add.at(load, 2 * sides + way, force[:, way, None] * n)
        return load

    def weight(self, density) -> np.ndarray:
        """Forces downwards of N/m^3, one value or one for each point."""
        load = np.zeros(2 * self.size)
        np.add.at(load, 2 * self.cells + 1, -np.einsum("cp,pn->cn", self.volume * density, self.n))
        return load

    def stress(self, load: np.ndarray, strain: np.ndarray | None = None) -> np.ndarray:
        """Cells x points x 4. `strain`: free strain of heat and creep, same shape."""
        if strain is not None:
            force = np.einsum("cpkn,cpk->cn", self.db, strain)
            load = load + np.bincount(self.free.ravel(), force.ravel(), 2 * self.size)
        moved = self.solve(load)
        found = np.einsum("cpkn,cn->cpk", self.b, moved[self.free])
        if strain is not None:
            found = found - strain
        return np.einsum("cpkm,cpm->cpk", self.d, found)

    def creeps(self, load: np.ndarray, thermal: np.ndarray, kelvin: np.ndarray, law: CreepLaw, seconds: float, faster: float = 1.0, reduced: float = 0.67) -> dict:
        """Creep for `seconds` under steady load and heat: creep strain, and time over time to rupture with stress over `reduced`."""
        flow = np.zeros_like(thermal)
        damage, time, step, steps = np.zeros(kelvin.shape), 0.0, 1.0, 0
        while time < seconds * (1 - 1e-9):
            stress = self.stress(load, thermal + flow)
            seen = np.maximum(mises(stress), 1.0)
            away = stress.copy()
            away[..., :3] -= stress[..., :3].mean(axis=-1, keepdims=True)
            away[..., 3] *= 2  # shear as the angle
            rate = (1.5 * faster * law.rate(seen, kelvin) / seen)[..., None] * away
            # no place may lose more than 2 % of the larger of its stress and a tenth of the highest in a step
            quick = self.d[..., 0, 0] * np.abs(rate).max(axis=-1) / np.maximum(seen, 0.1 * seen.max())
            step = min(2 * step, 0.02 / max(quick.max(), 1e-30), seconds - time)
            damage += step / HOUR / law.hours(seen / reduced, kelvin)
            flow += step * rate
            time, steps = time + step, steps + 1
        return {"creep": flow, "damage": damage, "stress": stress, "steps": steps}


def creep_size(strain: np.ndarray) -> np.ndarray:
    """Equivalent creep strain; the shear is an angle."""
    r, z, t, s = np.moveaxis(strain, -1, 0)
    return np.sqrt(2 / 3 * (r**2 + z**2 + t**2 + s**2 / 2))
