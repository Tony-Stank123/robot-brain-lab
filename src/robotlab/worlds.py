"""Obstacles and objects. A world is a list of them, plus how grippy the floor is.

The same description is used for playing, testing and training. Objects are added to the model after
the machine, so they never change the machine's own numbers.
"""

import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco

BOX, SPHERE, CYLINDER = (
    mujoco.mjtGeom.mjGEOM_BOX,
    mujoco.mjtGeom.mjGEOM_SPHERE,
    mujoco.mjtGeom.mjGEOM_CYLINDER,
)
NORMAL_GRIP = 1.0
MAX_OBJECTS = 40
FLAG_FROM, FLAG_TO = 1.0, 20.0  # metres the flag can be away from the start


class WorldError(ValueError):
    """A world description is wrong. The message is safe to show to a beginner."""


@dataclass(frozen=True)
class Kind:
    label: str
    sizes: tuple[str, ...]  # what each size number means
    default: tuple[float, ...]  # metres
    movable: bool = False  # can it be pushed around at all?
    steps: int = 1


KINDS = {
    "box": Kind("Box", ("length", "width", "height"), (0.3, 0.3, 0.2), movable=True),
    "ball": Kind("Ball", ("radius",), (0.12,), movable=True),
    "pillar": Kind("Pillar", ("radius", "height"), (0.08, 0.6), movable=True),
    "wall": Kind("Wall", ("length", "thickness", "height"), (1.5, 0.08, 0.5)),
    "ramp": Kind("Ramp", ("length", "width", "height"), (1.2, 0.9, 0.2)),
    "stairs": Kind("Stairs", ("step length", "width", "step height"), (0.35, 1.0, 0.05), steps=4),
    "ice": Kind("Ice patch", ("length", "width"), (1.2, 1.2)),
    "gate": Kind("Gate", ("opening width", "opening height", "bottom"), (1.0, 0.9, 0.5)),
}


@dataclass(frozen=True)
class Object:
    kind: str
    x: float
    y: float
    size: tuple[float, ...] = ()  # empty means the usual size
    turn: float = 0.0  # degrees, anticlockwise from above
    movable: bool = False
    mass: float = 1.0  # kg, only for movable objects

    def __post_init__(self):
        kind = KINDS.get(self.kind)
        if kind is None:
            raise WorldError(f"There is no object called {self.kind!r}. Use: {', '.join(KINDS)}.")
        object.__setattr__(self, "size", tuple(self.size) or kind.default)
        if len(self.size) != len(kind.sizes):
            raise WorldError(f"A {self.kind} needs these sizes: {', '.join(kind.sizes)}.")
        numbers = (self.x, self.y, self.turn, self.mass, *self.size)
        if not all(isinstance(n, (int, float)) and math.isfinite(n) for n in numbers):
            raise WorldError(f"Every number of the {self.kind} must be an ordinary number.")
        if not all(0.001 <= n <= 20 for n in self.size) or max(abs(self.x), abs(self.y)) > 50:
            raise WorldError(f"The {self.kind} is too big, too small or too far away.")
        if self.movable and not kind.movable:
            raise WorldError(f"A {self.kind} can't be movable.")
        if self.movable and not 0.01 <= self.mass <= 500:
            raise WorldError("The mass must be from 0.01 to 500 kg.")

    def shapes(self) -> list[tuple[Any, list[float], list[float], float]]:
        """Its solid parts: shape, half sizes, centre and upward tilt, seen from the object itself."""
        s = self.size
        if self.kind in ("box", "wall"):
            return [(BOX, [s[0] / 2, s[1] / 2, s[2] / 2], [0, 0, s[2] / 2], 0)]
        if self.kind == "ball":
            return [(SPHERE, [s[0], 0, 0], [0, 0, s[0]], 0)]
        if self.kind == "pillar":
            return [(CYLINDER, [s[0], s[1] / 2, 0], [0, 0, s[1] / 2], 0)]
        if self.kind == "ice":
            return [(BOX, [s[0] / 2, s[1] / 2, 0.001], [0, 0, 0.001], 0)]
        if self.kind == "ramp":  # a tilted slab, with its low half under the floor
            slope, half = math.atan2(s[2], s[0]), math.hypot(s[0], s[2]) / 2
            thick = s[2] / 2 + 0.02
            centre = [thick * math.sin(slope), 0, s[2] / 2 - thick * math.cos(slope)]
            return [(BOX, [half, s[1] / 2, thick], centre, slope)]
        if self.kind == "stairs":
            up = [(i + 1) * s[2] for i in range(KINDS["stairs"].steps)]
            return [
                (BOX, [s[0] / 2, s[1] / 2, h / 2], [(i + 0.5) * s[0], 0, h / 2], 0)
                for i, h in enumerate(up)
            ]
        width, height, bottom, bar = *s, 0.03
        side = [bar, bar, (bottom + height) / 2 + bar]
        return [
            (BOX, side, [0, -(width / 2 + bar), side[2]], 0),
            (BOX, side, [0, width / 2 + bar, side[2]], 0),
            (BOX, [bar, width / 2, bar], [0, 0, bottom - bar], 0),
            (BOX, [bar, width / 2, bar], [0, 0, bottom + height + bar], 0),
        ]


@dataclass(frozen=True)
class World:
    objects: tuple[Object, ...] = ()
    grip: float = NORMAL_GRIP  # 1 is a normal floor, 0.1 is like ice
    name: str = "Empty floor"
    flag: tuple[float, float] | None = None  # x and y of the place to reach

    def __post_init__(self):
        if len(self.objects) > MAX_OBJECTS:
            raise WorldError(f"A world can hold {MAX_OBJECTS} objects at most.")
        if not (isinstance(self.grip, (int, float)) and 0.01 <= self.grip <= 3):
            raise WorldError("Grip must be from 0.01 to 3.")
        if self.flag is not None:
            object.__setattr__(self, "flag", _checked_flag(self.flag))

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "World":
        try:
            objects = tuple(Object(**o) for o in value.get("objects", ()))
            return cls(
                objects,
                value.get("grip", NORMAL_GRIP),
                str(value.get("name", ""))[:60],
                value.get("flag"),
            )
        except (TypeError, AttributeError) as e:
            raise WorldError(f"This isn't a world description: {e}") from None

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path: Path) -> "World":
        try:
            return cls.from_dict(json.loads(Path(path).read_text(encoding="utf8")))
        except json.JSONDecodeError as e:
            raise WorldError(f"{Path(path).name} isn't a world file: {e}") from None

    def fixed(self) -> Iterable[tuple[int, Object]]:
        return ((i, o) for i, o in enumerate(self.objects) if not o.movable)

    def movable(self) -> Iterable[tuple[int, Object]]:
        return ((i, o) for i, o in enumerate(self.objects) if o.movable)

    def add_to(self, scene: mujoco.MjSpec) -> None:
        for i, thing in (*self.fixed(), *self.movable()):
            add_object(scene, i, thing)


def _checked_flag(flag: Any) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in flag)
    except (TypeError, ValueError):
        raise WorldError("The flag needs two numbers: x and y, in metres.") from None
    if not FLAG_FROM <= math.hypot(x, y) <= FLAG_TO:
        raise WorldError(
            f"Put the flag {FLAG_FROM:.0f} to {FLAG_TO:.0f} metres away from where the machine starts."
        )
    return x, y


def add_object(scene: mujoco.MjSpec, i: int, thing: Object) -> None:
    half = math.radians(thing.turn) / 2
    body = scene.worldbody.add_body(
        name=f"object{i}", pos=[thing.x, thing.y, 0], quat=[math.cos(half), 0, 0, math.sin(half)]
    )
    if thing.movable:
        body.add_freejoint(name=f"object{i}")
    for n, (shape, size, centre, tilt) in enumerate(thing.shapes()):
        geom = body.add_geom(name=f"object{i}_{n}", type=shape, size=size, pos=centre)
        geom.quat = [math.cos(tilt / 2), 0, -math.sin(tilt / 2), 0]
        geom.condim = 6 if thing.kind == "ball" else 3
        if thing.movable:
            geom.mass = thing.mass
        if thing.kind == "ice":
            geom.priority, geom.friction = 2, [0.05, 5e-3, 5e-4]


EMPTY = World()
PRESETS = {
    "empty": EMPTY,
    "flag": World(
        (
            Object("wall", 1.8, 0.35, (1.7, 0.1, 0.5), turn=90),
            Object("wall", 3.4, -0.55, (1.7, 0.1, 0.5), turn=90),
            Object("pillar", 2.6, 1.3, (0.12, 0.6)),
            Object("pillar", 4.3, 0.75, (0.12, 0.6)),
            Object("box", 2.6, -0.9, (0.3, 0.3, 0.3)),
        ),
        name="Flag course",
        flag=(5.0, 0.0),
    ),
    "obstacles": World(
        (
            Object("box", 1.6, 0.35, (0.25, 0.25, 0.25), movable=True, mass=0.6),
            Object("ball", 2.4, -0.2, movable=True, mass=0.3),
            Object("pillar", 3.2, 0.7),
            Object("pillar", 3.2, -0.7),
            Object("ramp", 4.8, 0.0, (1.4, 1.2, 0.15)),
            Object("box", 6.1, 0.0, (1.2, 1.2, 0.15)),
        ),
        name="Obstacle course",
    ),
    "ice": World((Object("ice", 2.0, 0.0, (2.0, 2.0)),), name="Ice patch"),
    "stairs": World((Object("stairs", 1.8, 0.0, (0.4, 1.4, 0.04)),), name="Low stairs"),
    "gates": World(
        (Object("gate", 2.0, 0.0), Object("gate", 4.0, 0.5, turn=20), Object("gate", 6.0, 0.0)),
        name="Gates",
    ),
}
