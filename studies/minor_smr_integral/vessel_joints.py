"""Lower head, drain openings, flange and the edge of the salt as bodies of revolution. Writes vessel_joints.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/vessel_joints.py       some minutes on five processes

Targets J1 to J9: docs/design/design-review.md, forty-second round. J1 is in tests/test_revolved.py.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import math  # noqa: E402
import sys  # noqa: E402
import tomllib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import earthquake_study  # noqa: E402
import vessel_wall  # noqa: E402

from minor.data.salt import load_salt  # noqa: E402
from minor.design import creep  # noqa: E402
from minor.design.integral import load_choices, load_operation, work_out  # noqa: E402
from minor.design.revolved import Body, Mesh, creep_size, intensity  # noqa: E402
from minor.design.smr import load_limits  # noqa: E402

HOT, COVER = 977.6, 590.0  # K: hot event and cover, as in vessel_ends.py
FLANGE_HOT = 700.0  # K of the flange in the hot event, as in vessel_ends.py
SIDES = (40.0, 60.0)  # W/(m^2 K), radiation from the wall over the salt to the inside and outside
HUB, COVER_WALL = 0.47, 0.25  # m, height of the hub and thickness of the cover, as drawn
HUB_WIDE, LEDGE = 0.12, 0.38  # m: hub at the flange over the wall; the flange goes on beyond the edge of the concrete, less 50 mm
BEARS = 0.06  # m from the edge of the concrete to the line on which the flange stands
LOADED = 3.0  # m, radius at which the cover rests on the flange, close to the inner edge
PIPE, PAD, PAD_WIDE, PIPE_LONG = 0.010, 0.040, 0.15, 0.30  # m: wall of a drain line, pad round its opening, its width, length of pipe looked at
STANDING = 6 * 12e3 + 3 * 8e3  # kg on the cover, as in vessel_ends.py
# The surroundings. above, flange: K that the wall sees over the salt, and at the flange; fall: m under the flange in which one goes over into the
# other; head, opening, left: share of the heat loss that lagging leaves under the head, round the drain openings, and on the wall from `below` m under the end of the salt upwards
DRAWN = {"above": 725.0, "flange": 500.0, "fall": 0.8, "head": 1.0, "opening": 1.0, "below": 0.0, "left": 1.0}  # as in vessel_ends.py
CHANGED = (lambda v: {"above": 800.0, "flange": 500.0, "fall": v["flange_fall"], "head": v["lagging_head"], "opening": v["lagging_openings"], "below": v["lagging_below"],
                      "left": v["lagging_wall"]})(load_choices()["vessel"])  # as in the design file
FLAT = {"flange_height": 0.28, "head_wall": 0.088, "head_depth_share": 0.25, "lagging_head": 1.0, "lagging_wall": 1.0}
COOLER = (900.0, 930.0)  # K, milder events of 100 h
EVENTS = ("all_pumps_fast_coast", "steam_lost_rods_30_s", "coolant_lost_rods_30_s")
STOPS, YEARS, STEP = 200, 30, 2.0  # s of a step in the events
SPENT = 10.0  # times less life for metal that saw neutrons, assumed
FAULTS = {"strength": 0.95, "room": 1.2}
GRAVITY = 9.81


def expands(kelvin):
    """Free strain from 300 K on, with the slope of ORNL-4541 that vessel_wall.py uses."""
    low, high = 5.7e-6 * 1.8, 9.5e-6 * 1.8
    return low * (kelvin - 300) + (high - low) * (kelvin - 300) ** 2 / 2 / 678


def grades(pieces) -> np.ndarray:
    """Edges of cells: (length, cells) one after the other."""
    edges = [0.0]
    for length, cells in pieces:
        edges += list(edges[-1] + length * np.arange(1, cells + 1) / cells)
    return np.array(edges)


def skins(cells: int) -> np.ndarray:
    """Edges of an even number of cells through the metal, narrow at both faces, where creep does its damage."""
    return (1 - np.cos(np.pi * np.linspace(0, 1, cells + 1))) / 2


def dished(inner: tuple[float, float], outer: tuple[float, float], low: float):
    """Half ellipsoids: v goes along the normal of the inner one until the outer one."""
    a, b = inner
    angles = np.linspace(0, math.pi / 2, 4001)
    way = np.concatenate([[0], np.cumsum(np.hypot(np.diff(a * np.sin(angles)), np.diff(b * np.cos(angles))))])

    def place(u, v):
        t = np.interp(u * way[-1], way, angles)
        r, z = a * math.sin(t), -b * math.cos(t)
        normal = np.array([math.sin(t) / a, -math.cos(t) / b])
        normal /= np.linalg.norm(normal)
        c, d = outer
        p, q, s = (normal[0] / c) ** 2 + (normal[1] / d) ** 2, r * normal[0] / c**2 + z * normal[1] / d**2, (r / c) ** 2 + (z / d) ** 2 - 1
        far = (-q + math.sqrt(q * q - p * s)) / p
        return (0.0 if t == 0 else r + v * far * normal[0], low + z + v * far * normal[1])
    return place, way[-1]


class Vessel:
    """Head, wall, hub and flange in one mesh."""

    def __init__(self, size: dict, share: float, head_wall: float, rust: float, fine: int = 1, rest: dict = DRAWN):
        self.rest = rest
        self.size, r, w = size, size["inner"] + rust, size["outer"]
        # over the plate that holds the graphite down there is gas beside the modules, so the salt touches the wall only up to the top of the gap
        self.level, self.low, top = size["end"], -size["end"], size["cover"]
        depth = share * size["inner"]
        self.depth, self.edge = depth, size["pit"]
        rim_high = size["flange_height"]
        self.ring = top - rim_high
        mesh, through = Mesh(), skins(8 * fine)
        place, arc = dished((r, depth + rust), (w, depth + head_wall), self.low)
        self.arc = arc
        head = mesh.block(place, grades([(0.5, 15 * fine), (0.5, 35 * fine)]), through, "head")
        tall, hub, ring = top - self.low, top - rim_high - HUB, top - rim_high
        outside = lambda z: w + HUB_WIDE * np.clip((z - hub) / HUB, 0, 1)  # noqa: E731
        near, round_level = 0.9, 1.0
        pieces = [(near, 27), (self.level - self.low - near - round_level, 50), (round_level, 40), (round_level, 40), (hub - self.level - round_level - near, 40), (near, 27), (HUB, 20), (rim_high, 12)]
        edges = grades([(length / tall, cells * fine) for length, cells in pieces])
        wall = mesh.block(lambda u, v: (r + (outside(self.low + u * tall) - r) * v, self.low + u * tall), edges, through, "wall")
        rim, out = w + HUB_WIDE, size["pit"] + LEDGE - 0.05
        flange = mesh.block(lambda u, v: (rim + (out - rim) * u, ring + rim_high * v), np.linspace(0, 1, 24 * fine + 1), 12 * fine, "flange")
        self.body = body = Body(mesh)
        self.wet = np.concatenate([head["inner"], self._below(body, wall["inner"])])
        self.dry = self._above(body, wall["inner"])
        beside = self._below(body, wall["outer"])
        high = body.x[beside[:, 1], 1] > self.level - rest["below"]
        self.back = [(head["outer"], rest["head"]), (beside[~high], 1.0), (beside[high], rest["left"])]
        self.cold = np.concatenate([self._above(body, wall["outer"], ring), flange["inner"], flange["outer"], flange["end"], wall["end"]])
        self.pressed = {"wet": head["inner"], "side": self._below(body, wall["inner"]), "gas": self.dry}
        bears = np.flatnonzero(np.abs(body.x[:, 1] - ring) < 1e-9)
        bears = bears[body.x[bears, 0] > rim + 1e-6]
        self.foot = int(bears[np.argmin(np.abs(body.x[bears, 0] - self.edge - BEARS))])
        lid = np.flatnonzero(np.abs(body.x[:, 1] - top) < 1e-9)
        self.seat = int(lid[np.argmin(np.abs(body.x[lid, 0] - LOADED))])
        self.axis = [(int(i), 0) for i in np.flatnonzero(body.x[:, 0] < 1e-9)]
        reach = math.sqrt(size["inner"] * size["wall"])
        z, names = body.centre[:, 1], body.names
        self.joint = ((names == "head") & ((1 - body.along) * arc < reach)) | ((names == "wall") & ((z < self.low + reach) | (np.abs(z - self.level) < reach) | (z > hub - reach))) | (names == "flange")
        self.zone = np.where(names == "flange", "flange", np.where(names == "head", "head", np.where(z < self.low + 1.2, "head", np.where(z > hub - 1.2, "flange", np.where(np.abs(z - self.level) < 1.2, "salt_ends", "wall")))))
        # the line on which the flange stands is a point here, so the sections at it say nothing
        self.judged = ~((names == "flange") & (np.abs(body.centre[:, 0] - body.x[self.foot, 0]) < 0.05) | (names == "flange") & (body.centre[:, 0] > body.x[self.foot, 0]))

    def _below(self, body, sides):
        return sides[body.x[sides[:, 1], 1] < self.level]

    def _above(self, body, sides, until=1e9):
        z = body.x[sides[:, 1], 1]
        return sides[(z > self.level) & (z < until)]

    def dry_side(self, top: float, edge: float):
        return lambda r, z: np.interp(z, [self.ring - self.rest["fall"], self.ring], [edge, top])

    def held(self):
        return self.axis + [(self.foot, 1)]

    def load(self, pressure, gas: float, more: float = 0.0) -> np.ndarray:
        """Pressure on metal under the salt, one value or a function of r and z, gas over it, weight of metal and cover; `more`: Pa of pull in the wall on top of these."""
        body, middle = self.body, np.array([0.0, 0.0])
        out = body.pressure(self.pressed["wet"], pressure, middle)
        for name, value in (("side", pressure), ("gas", gas)):
            sides = self.pressed[name]
            # each side pushed from the axis at its own height
            out += sum_sides(body, sides, value)
        out += body.weight(8860 * GRAVITY)
        cover = math.pi * self.body.x[:, 0].max() ** 2 * COVER_WALL * 8860 + STANDING
        out[2 * self.seat + 1] -= cover * GRAVITY
        if more:
            # the graphite pushes sideways on the wall beside it, not on the head
            low = (body.at[..., 1] > self.low) & (body.at[..., 1] < 0)
            area = math.pi * (self.size["outer"] ** 2 - self.size["inner"] ** 2)
            out += body.weight(np.where(low, more * area / (body.volume * low).sum(), 0.0))
        return out


def sum_sides(body, sides, value):
    """Pressure from the inside on upright sides."""
    return body.pressure(sides, value, np.array([0.0, float(body.x[sides[:, 1], 1].mean())]))


class Opening:
    """A drain line through a shell that is a sphere with the radius of the middle of the head, with the pad on its outside."""

    def __init__(self, bore: float, crown: float, head_wall: float, rust: float, fine: int = 1, rest: dict = DRAWN):
        self.rest = rest
        mesh, a, b = Mesh(), bore / 2 + rust, bore / 2 + PIPE
        inner, outer = crown + rust, crown + head_wall
        reach = 1.0
        skin = lambda r, high: -math.sqrt(high**2 - r**2)  # noqa: E731
        pad = lambda r: PAD * float(np.interp(r, [b, b + PAD_WIDE, b + PAD_WIDE + PAD], [1, 1, 0]))  # noqa: E731
        metal, pipe = skins(10 * fine), 2 * fine
        corner = mesh.block(lambda u, v: ((r := a + (b - a) * u), skin(r, inner) + (skin(r, outer) - pad(b) - skin(r, inner)) * v), np.linspace(0, 1, pipe + 1), metal, "corner")
        shell_edges = grades([(PAD_WIDE, 12 * fine), (PAD, 4 * fine), (reach - PAD_WIDE - PAD, 24 * fine)])
        shell = mesh.block(lambda u, v: ((r := b + u), skin(r, inner) + (skin(r, outer) - pad(r) - skin(r, inner)) * v), shell_edges, metal, "opening")
        # the pipe goes down from the outer face of the corner
        line = mesh.block(lambda u, v: ((r := a + (b - a) * v), skin(r, outer) - pad(b) - u), grades([(0.06, 8 * fine), (PIPE_LONG - 0.06, 12 * fine)]), pipe, "line")
        self.body = body = Body(mesh)
        bore_side = corner["start"]
        self.wet = np.concatenate([corner["inner"], shell["inner"], bore_side, line["inner"]])
        self.back = [(shell["outer"], rest["opening"])]
        self.top, self.bores, self.tip = np.concatenate([corner["inner"], shell["inner"]]), np.concatenate([bore_side, line["inner"]]), line["end"]
        self.a, self.b, far = a, b, np.unique(shell["end"])
        # cut by a cone with its tip in the middle of the sphere; the normal of the cut is square to the radius there
        ways = body.x[far] / np.linalg.norm(body.x[far], axis=1)[:, None]
        self.slide = [(int(i), np.array([-w[1], w[0]])) for i, w in zip(far, ways, strict=True)]
        names = body.names
        self.zone = np.where(names == "line", "line", "opening")
        self.joint = np.ones(len(names), bool)
        # the corner under the pad is drawn without its fillet, so 10 mm beside it are left out; so is the cut at the far end
        start = np.where(names == "opening", body.along, np.where(names == "line", body.along, 0.0))
        self.judged = (names != "corner") & (start > 0.010) & ~((names == "opening") & (body.along > 0.7))

    def held(self):
        return []

    def load(self, pressure, gas: float, more: float = 0.0) -> np.ndarray:
        body = self.body
        pressure = pressure(0.0, -math.inf) if callable(pressure) else pressure
        out = body.pressure(self.top, pressure, np.array([0.0, 0.0]))
        # the lines are bent by what hangs on them, which is not known; only the pressure on their closed end is counted
        out += sum_sides(body, self.bores, pressure)
        out += body.pressure(self.tip, -pressure * self.a**2 / (self.b**2 - self.a**2), np.array([0.0, 0.0]) + [self.a, 0.0])
        return out


def heated(shape, salt: float, flux: float, film: float, source, edge: float, top: float, conducts: float):
    """Matrix and load of heat. `edge`, `top`: K seen by the wall at the level of the salt and at the flange."""
    body = shape.body
    films, fluxes = [(shape.wet, film, salt)], [(sides, -flux * share) for sides, share in shape.back if len(sides)]
    if isinstance(shape, Vessel):
        seen = shape.dry_side(top, edge)
        films += [(shape.dry, SIDES[0], seen), (shape.cold, SIDES[1] * shape.rest["left"], seen)]
    return body.heat(conducts, films, fluxes, source)


def strained(kelvin):
    out = np.zeros((*kelvin.shape, 4))
    out[..., :3] = expands(kelvin)[..., None]
    return out


def look(shape, data: dict, histories: dict, whole: bool = True) -> dict:
    """All judged numbers of one shape."""
    body, out = shape.body, {}
    salt, flux, film, conducts = data["salt"], data["flux"], data["film"], data["conducts"]
    beside = np.where((np.abs(body.at[..., 1]) < data["end"]), data["heat"], 0.0) if isinstance(shape, Vessel) else None
    zones = [z for z in np.unique(shape.zone[shape.judged])]
    joint, judged = shape.joint, shape.judged

    def steady(at, loses, edge, top):
        matrix, load = heated(shape, at, loses, film, beside, edge, top, conducts)
        return splu(matrix).solve(load)

    above, flange = shape.rest["above"], shape.rest["flange"]
    usual = steady(salt, flux, above, flange)
    kelvin = body.at_points(usual)
    body.stiffen(np.interp(kelvin - 273.15, *(creep.load_alloy()["modulus"][k] for k in ("temperature", "value"))) * 1e9, shape.held(), getattr(shape, "slide", ()))
    load = shape.load(data["pressure"], data["gas"])

    def event_at(at):
        return body.at_points(steady(at, flux * (at / salt) ** 4, at, FLANGE_HOT))
    hot = event_at(HOT)

    def worst(values, where):
        place = np.flatnonzero(where)[np.argmax(values[where])]
        return float(values[place]), place

    def spot(place):
        r, z = body.centre[place]
        return {"r": float(r), "z": float(z)}

    # J3 and J8: load alone
    weld = data["weld"]
    shaken = (data["shaken"], FAULTS["strength"], FAULTS["room"])
    for name, at, more, strength, room in (("load", hot, 0.0, 1.0, 1.0), ("faults", hot, *shaken), ("faults_900_K", event_at(900.0), *shaken)):
        found = body.section(body.stress(shape.load(data["pressure"] if name == "load" else raised(data), data["gas"], more)))
        allowed = np.array([creep.allowable(t) for t in body.of_sections(at)]) * weld * strength * room
        mean = intensity(found.mean)
        both = np.maximum(intensity(found.mean + found.bending), intensity(found.mean - found.bending))
        for zone in zones:
            here = judged & (shape.zone == zone)
            used_mean, used_both = mean / np.where(joint, 1.5, 1.0) / allowed, both / 1.5 / allowed
            a, i = worst(used_mean, here)
            b, j = worst(used_both, here)
            out[f"{name}.{zone}"] = {"mean": float(mean[i]), "mean_used": a, "with_bending": float(both[j]), "with_bending_used": b, **spot(j)}
    if not whole:
        out["operation"] = {z: float(worst(both_of(body, body.stress(load, strained(kelvin))), judged & (shape.zone == z))[0]) for z in zones}
        return out

    # J4: every state against every other
    states, lows, highs = [np.zeros((len(body.names), 8))], [np.full(len(body.names), 300.0)], [np.full(len(body.names), 300.0)]

    def keep(t):
        found = body.section(body.stress(load, strained(t)))
        states.append(np.concatenate([found.mean, found.bending], axis=1))
        lows.append(body.of_sections(t, np.min)), highs.append(body.of_sections(t))
    keep(kelvin)
    parts = {"stop": [0, 1]}
    stores = body.stores(vessel_wall.CAPACITY) / STEP
    for event, (times, seen) in histories.items():
        field, first = usual.copy(), len(states)
        shift = salt - seen[0]
        matrix, zero = heated(shape, 0.0, flux, film, beside, above, flange, conducts)
        ones = heated(shape, 1.0, flux, film, beside, above, flange, conducts)[1] - zero
        solve = splu((matrix + stores).tocsc()).solve
        for number in range(1, int(times[-1] / STEP) + 1):
            field = solve(stores @ field + zero + ones * (float(np.interp(number * STEP, times, seen)) + shift))
            if number % 2 == 0:
                keep(body.at_points(field))
        parts[event] = [0, 1, *range(first, len(states))]
    states, lows, highs = np.array(states), np.array(lows), np.array(highs)
    limit_of = np.vectorize(creep.allowable)
    strong_low, strong_high = limit_of(lows), limit_of(highs)
    for event, rows in {**parts, "any_two": list(range(len(states)))}.items():
        best = np.zeros(len(body.names))
        size = np.zeros(len(body.names))
        for i in rows:
            change = states[rows] - states[i]
            span = np.maximum(intensity(change[..., :4] + change[..., 4:]), intensity(change[..., :4] - change[..., 4:]))
            share = span / (1.5 * (np.maximum(strong_low[rows], strong_low[i]) + np.minimum(strong_high[rows], strong_high[i])))
            k = share.argmax(axis=0)
            better = share[k, np.arange(len(best))] > best
            best[better], size[better] = share[k, np.arange(len(best))][better], span[k, np.arange(len(best))][better]
        for zone in zones:
            used, i = worst(best, judged & (shape.zone == zone))
            out[f"range.{event}.{zone}"] = {"range": float(size[i]), "used": used, **spot(i)}

    # J5 to J7: creep
    law = creep.creep_law()
    seconds = YEARS * load_limits()["capacity_factor"] * 365.25 * 86400
    for name, t, long, runs in (("years", kelvin, seconds, STOPS), ("hot_event", hot, 100 * 3600.0, 1), *((f"event_{at:.0f}_K", event_at(at), 100 * 3600.0, 1) for at in COOLER)):
        weak = replace(law, rupture=(law.rupture[0] - 2 * law.rupture_scatter * float(t[t > 725].mean()), *law.rupture[1:]))
        found = body.creeps(load, strained(t), t, weak, long / runs, faster=math.exp(2 * law.scatter))
        through = body.section(found["creep"])
        mean, most = runs * creep_size(through.mean), runs * body.of_sections(creep_size(found["creep"]).max(axis=1))
        damage = runs * SPENT * body.of_sections(found["damage"].max(axis=1))
        for zone in zones:
            here = judged & (shape.zone == zone)
            d, i = worst(damage, here)
            out[f"{name}.{zone}"] = {"creep_mean": worst(mean, here)[0], "creep_most": worst(most, here)[0], "damage": d, **spot(i), "steps": found["steps"]}
    return out


def raised(data):
    """The pressure of the salt in an earthquake that also pushes upwards."""
    more = 1 + data["upward"] * data["static_share"]
    whole = data["pressure"]
    return (lambda r, z: more * whole(r, z)) if callable(whole) else more * whole


class ByHeight:
    """Pressure on the metal of a deeper head: that of the present foot, and the weight of the salt from there."""

    def __init__(self, foot: float, at: float, weight: float, deepest: float):
        self.foot, self.at, self.each, self.deepest = foot, at, weight, deepest

    def __call__(self, r, z):
        return self.foot + self.each * (self.at - np.maximum(z, self.deepest))


def both_of(body, field):
    found = body.section(field)
    return np.maximum(intensity(found.mean + found.bending), intensity(found.mean - found.bending))


def known(flat: bool = False) -> dict:
    """Numbers of the design; `flat`: with the head of a quarter of the radius and no lagging, as it was drawn first."""
    choices, operation = load_choices(), load_operation()
    if flat:
        choices["vessel"] |= FLAT
    built = work_out(choices)
    size = built["size"]
    layer = next(c for c in tomllib.loads((HERE / "boron_layer.toml").read_text(encoding="utf-8"))["case"] if c["layer"] == size["layer"])
    wall = tomllib.loads((HERE / "vessel_wall.toml").read_text(encoding="utf-8"))
    shaken = earthquake_study.work(built, choices)["vessel"]
    salt = operation["inlet_temperature"]
    static = built["pressure"] - choices["vessel"]["gas_pressure"]
    return {"size": size, "end": size["end"], "salt": salt, "flux": wall["metal"]["heat_flux_out"], "film": wall["film"]["at_full_flow"], "conducts": wall["metal"]["conductivity"],
            "heat": 1e6 * layer["vessel_heat_mean_W_cm3"], "pressure": built["pressure"], "gas": choices["vessel"]["gas_pressure"], "weld": choices["vessel"]["weld_efficiency"],
            "rust": choices["vessel"]["corrosion"], "shaken": shaken["bending"], "upward": 0.3, "static_share": static / built["pressure"], "line": choices["tank"]["line"],
            "head_wall": size["head_wall"], "share": choices["vessel"]["head_depth_share"]}


def shape_of(data: dict, share: float, which: str, fine: int = 1, rest: dict = DRAWN):
    if which == "vessel":
        return Vessel(data["size"], share, data["head_wall"], data["rust"], fine, rest)
    return Opening(data["line"], data["size"]["inner"] / share, data["head_wall"], data["rust"], fine, rest)  # a^2 / b of the ellipsoid


def work(job) -> dict:
    data, histories, share, which, fine, rest = job
    if rest == CHANGED:
        size = data["size"]
        weight = load_salt("msre_fuel").density(data["salt"]) * GRAVITY
        data = data | {"pressure": ByHeight(data["pressure"], -size["end"] - size["head"], weight, -size["end"] - size["head"])}
    return look(shape_of(data, share, which, fine, rest), data, histories, whole=fine == 1 or rest == CHANGED)


def main():
    data, design = known(flat=True), known()
    with ProcessPoolExecutor(5) as pool:
        histories = dict(zip(EVENTS, pool.map(vessel_wall.returned, EVENTS), strict=True))
        depths = (data["share"], 0.30, 0.35, 0.40, 0.45, 0.50)
        jobs = [(data, histories, s, which, fine, DRAWN) for fine in (1, 2) for s in depths for which in ("vessel", "opening")]
        jobs += [(design, histories, design["share"], which, fine, CHANGED) for fine in (1, 2) for which in ("vessel", "opening")]
        results = list(pool.map(work, jobs))
    lines = ["# Written by vessel_joints.py. Pa, m, share of the limit (used). r, z: place, z over the middle of the core. Damage with a tenth of the life."]
    for (_, _, share, which, fine, rest), found in zip(jobs, results, strict=True):
        for name, row in found.items():
            head = f"{'changed' if rest == CHANGED else f'depth_{100 * share:.0f}'}{'' if fine == 1 else '_fine'}.{which}.{name}"
            lines += [f"\n[{head}]", *(f"{k} = {v:.5g}" for k, v in row.items())]
    finer = {}
    for (_, _, share, which, fine, rest), found in zip(jobs, results, strict=True):
        if fine == 2:
            plain = results[next(i for i, j in enumerate(jobs) if j[2:] == (share, which, 1, rest))]
            for name, row in found.items():
                if name.startswith("load"):
                    key = f"{'changed' if rest == CHANGED else f'depth_{100 * share:.0f}'}_{which}_{name.split('.')[1]}"
                    finer[key] = max(abs(row[k] / plain[name][k] - 1) for k in ("mean", "with_bending"))
    lines += ["\n[finer_cells_change]", *(f"{k} = {v:.5g}" for k, v in finer.items())]
    radius = data["size"]["inner"]
    down = max(data["gas"], STANDING * GRAVITY / math.pi / radius**2 + COVER_WALL * 8860 * GRAVITY)
    cover = {"stress": 3 * 3.3 / 8 * down * (radius / COVER_WALL) ** 2 / 0.5, "limit": 1.5 * creep.allowable(COVER)}
    lines += ["\n[cover]", *(f"{k} = {v:.5g}" for k, v in cover.items())]
    (HERE / "vessel_joints.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
