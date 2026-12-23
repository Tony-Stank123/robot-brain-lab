"""The flag: which way leads to it, how far that still is, and when a machine has arrived.

The way is found on a map of the world, seen from above, that knows how high every spot is and what this
machine can step on. Only the points given in training use the map. A brain never sees it: it feels where
the flag is, and what is around it.
"""

import heapq
import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch

from .robots import load_robot
from .worlds import CYLINDER, SPHERE, Object, World

REACHED = 0.4  # metres from the middle of the body to the flag
CELL = 0.1  # metres between two spots on the map
LEVEL = 0.02  # metres between two heights
MARGIN = 3.0  # metres of map around the start and the flag
CLEAR = 0.25  # metres it is wise to stay away from walls
LIGHT = 3.0  # kg. Anything lighter that can move is pushed aside instead of walked around
STEP_UP = {"legs": 0.36, "wheels": 0.2, "rotors": 0.0}  # share of its height it can step up
_AROUND = [(i, j, CELL * math.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]


def steer_to(flag: torch.Tensor, limits: tuple[float, float, float]) -> torch.Tensor:
    """The command that heads straight for the flag, ignoring anything in between."""
    bearing = torch.atan2(flag[:, 1], flag[:, 0])
    there = (flag.norm(dim=1) / REACHED).clamp(max=1)  # with no flag to go to, it stays where it is
    forward = limits[0] * torch.cos(bearing).clamp(min=0) * there
    turn = (2 * bearing).clamp(-limits[2], limits[2])
    return torch.stack([forward, torch.zeros_like(forward), turn], dim=1)


@dataclass(frozen=True)
class Course:
    """A world with a flag, as one kind of machine sees it."""

    flag: tuple[float, float]
    corner: tuple[float, float]  # x and y of the first spot on the map
    way: np.ndarray  # metres still to go from every spot
    surface: np.ndarray  # how high the ground is at every spot
    reachable: bool  # is there a way from the start without climbing too high?
    places: tuple[tuple[float, float, float], ...]  # free spots to practise from: x, y and height
    _ready: dict = field(default_factory=dict, compare=False, repr=False)  # the map on each device

    @property
    def length(self) -> float:
        """Metres from the start to the flag, the shortest way round."""
        return float(self.to_go(torch.zeros(1, 2))[0])

    @property
    def seconds(self) -> float:
        """How long one try may take. Slow, but not standing still."""
        return float(np.clip(round(6 + self.length / 0.35), 10, 60))

    def to_go(self, spots: torch.Tensor) -> torch.Tensor:
        """Metres still to go from each x, y. Smooth between the spots of the map."""
        key = str(spots.device)
        if key not in self._ready:
            self._ready[key] = torch.tensor(self.way, dtype=torch.float32, device=spots.device)
        way = self._ready[key]
        spots = torch.nan_to_num(spots)  # broken physics must not read outside the map
        most = torch.tensor([way.shape[0] - 1.001, way.shape[1] - 1.001], device=spots.device)
        at = (spots - torch.tensor(self.corner, device=spots.device)) / CELL
        inside = torch.minimum(at.clamp(min=0), most).float()
        i, part = inside.long(), inside - inside.floor()
        x, y, u, v = i[:, 0], i[:, 1], part[:, 0], part[:, 1]
        between = (
            way[x, y] * (1 - u) * (1 - v)
            + way[x + 1, y] * u * (1 - v)
            + way[x, y + 1] * (1 - u) * v
            + way[x + 1, y + 1] * u * v
        )
        return between + CELL * (at - inside).norm(dim=1)  # off the map, first come back to it

    def surface_at(self, x: float, y: float) -> float:
        i, j = (round((v - c) / CELL) for v, c in zip((x, y), self.corner, strict=True))
        high, wide = self.surface.shape
        return float(self.surface[min(max(i, 0), high - 1), min(max(j, 0), wide - 1)])


def _solid(things, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> np.ndarray:
    """Which points of the map are inside something. Shaped [x, y, z]."""
    found = np.zeros((len(xs), len(ys), len(zs)), bool)
    for thing in things:
        turn = math.radians(thing.turn)
        for shape, half, centre, tilt in thing.shapes():
            reach = math.hypot(*half) + math.hypot(*centre)
            i = np.flatnonzero(abs(xs - thing.x) <= reach)
            j = np.flatnonzero(abs(ys - thing.y) <= reach)
            if not len(i) or not len(j):
                continue
            east, north, up = np.meshgrid(xs[i] - thing.x, ys[j] - thing.y, zs, indexing="ij")
            ahead = math.cos(turn) * east + math.sin(turn) * north - centre[0]
            left = -math.sin(turn) * east + math.cos(turn) * north - centre[1]
            up = up - centre[2]
            along = math.cos(tilt) * ahead + math.sin(tilt) * up
            up = -math.sin(tilt) * ahead + math.cos(tilt) * up
            if shape == SPHERE:
                inside = along**2 + left**2 + up**2 <= half[0] ** 2
            elif shape == CYLINDER:
                inside = (along**2 + left**2 <= half[0] ** 2) & (abs(up) <= half[1])
            else:
                inside = (abs(along) <= half[0]) & (abs(left) <= half[1]) & (abs(up) <= half[2])
            found[np.ix_(i, j)] |= inside
    return found


def _heights(things, xs: np.ndarray, ys: np.ndarray, robot) -> np.ndarray:
    """How high the ground is that this machine would stand on, at every spot."""
    if robot.flies:  # it holds one height, so anything there is a wall
        band = np.arange(robot.standing_height - 0.15, robot.standing_height + 0.16, LEVEL)
        return _solid(things, xs, ys, band).any(axis=2) * 5.0
    top = max([2 * _tallest(t) for t in things], default=0.0) + LEVEL
    levels = np.arange(LEVEL / 2, min(top, 3.0), LEVEL)
    solid = _solid(things, xs, ys, levels)
    room = 1.4 * robot.standing_height  # it can't stand where there is less space than this
    surface = np.zeros((len(xs), len(ys)))
    for k, z in enumerate(levels):
        surface = np.where(solid[:, :, k] & (z - surface < room), z + LEVEL / 2, surface)
    return surface


def _tallest(thing: Object) -> float:
    return max(centre[2] + math.hypot(*half) for _, half, centre, _ in thing.shapes())


def _spread(way: np.ndarray, surface: np.ndarray, slow: np.ndarray, step_up: float, climb: bool):
    """Work outwards from the known spots, always from the nearest one. This is Dijkstra's method."""
    wide, deep = way.shape
    waiting = [(way[i, j], int(i), int(j)) for i, j in np.argwhere(np.isfinite(way))]
    heapq.heapify(waiting)
    while waiting:
        far, i, j = heapq.heappop(waiting)
        if far > way[i, j]:
            continue
        for di, dj, metres in _AROUND:
            a, b = i + di, j + dj
            if not (0 <= a < wide and 0 <= b < deep):
                continue
            if not climb and abs(surface[a, b] - surface[i, j]) > step_up:
                continue
            new = far + metres * slow[a, b]
            if new < way[a, b] - 1e-9:
                way[a, b] = new
                heapq.heappush(waiting, (new, a, b))


def _near(marks: np.ndarray, metres: float) -> np.ndarray:
    """Every spot within this distance of a marked one."""
    n, found = round(metres / CELL), np.zeros_like(marks)
    padded = np.pad(marks, n)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            if math.hypot(i, j) * CELL <= metres + 1e-9:
                found |= padded[n + i : n + i + marks.shape[0], n + j : n + j + marks.shape[1]]
    return found


def course_for(world: World, robot: str) -> Course:
    file = load_robot(robot).folder / "machine.toml"  # a machine can be brought in again
    return _course_for(world, robot, file.stat().st_mtime_ns if file.exists() else 0)


@lru_cache(maxsize=16)
def _course_for(world: World, robot: str, _: int) -> Course:
    if world.flag is None:
        raise ValueError("There is no flag in this world.")
    machine, (fx, fy) = load_robot(robot), world.flag
    low = [math.floor((min(0, f) - MARGIN) / CELL) * CELL for f in world.flag]
    size = [
        round((max(0, f) + MARGIN - at) / CELL) + 1 for f, at in zip(world.flag, low, strict=True)
    ]
    xs, ys = (at + CELL * np.arange(n) for at, n in zip(low, size, strict=True))
    light = [o for o in world.objects if o.movable and o.mass < LIGHT]
    surface = _heights([o for o in world.objects if o not in light], xs, ys, machine)
    step_up = STEP_UP[machine.kind] * machine.standing_height + LEVEL / 2

    edge = np.zeros_like(surface, bool)
    for axis in (0, 1):
        jump = abs(np.diff(surface, axis=axis)) > step_up
        edge |= np.insert(jump, 0, False, axis=axis) | np.insert(
            jump, jump.shape[axis], False, axis=axis
        )
    slow = np.where(_near(edge, CLEAR), 3.0, 1.0)  # keep away from walls if there is room

    def at(x: float, y: float) -> tuple[int, int]:
        return round((x - low[0]) / CELL), round((y - low[1]) / CELL)

    way = np.full(surface.shape, np.inf)
    way[at(fx, fy)] = 0.0
    _spread(way, surface, slow, step_up, climb=False)
    clean = np.isfinite(way)
    reachable = bool(clean[at(0, 0)])
    _spread(
        way, surface, slow, step_up, climb=True
    )  # so that every spot knows a way, even on a wall

    far, start = np.hypot(xs[:, None] - fx, ys[None] - fy), way[at(0, 0)]
    taken = _heights(light, xs, ys, machine) > 0
    free = clean & (slow == 1) & ~_near(taken, 0.5) & (far > 1.0) & (way < start + 1)
    if machine.flies:
        surface = np.zeros_like(surface)
    places = tuple((float(xs[i]), float(ys[j]), float(surface[i, j])) for i, j in np.argwhere(free))
    return Course(world.flag, (low[0], low[1]), way, surface, reachable, places)
