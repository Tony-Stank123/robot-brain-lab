"""Brains and sensors written in Python by you.

A brain defines one of:

    def act(senses, memory):      one robot, ordinary numbers and lists
    def act_all(senses, memory):  every robot at once with PyTorch, needed for training

A sensor defines NAMES (one name for each number) and:

    def read(world):              every robot at once, returns a tensor shaped [robots, numbers]

This is a convenience, not a sandbox: the code can do anything your own programs can do. It runs in the
simulation or training program, never in the web server.
"""

import linecache
import math
import traceback
from dataclasses import dataclass, fields
from typing import Any

import torch
from torch import Tensor

from .brains import BrainError, Observation

BEAMS = 16
MAX_NUMBERS = 64  # the most numbers one sensor may give


class ProgramError(BrainError, ValueError):
    """Your code has a mistake. The message says where, in plain words."""


@dataclass
class Surroundings:
    """What a sensor can measure. The same names work in play and in training.

    Everything is shaped [robots, size]. Metres, seconds and radians.
    """

    body_position: Tensor  # 3: x, y, height
    body_velocity: Tensor  # 3: forward, left, up, as the body sees it
    body_rotation: Tensor  # 3: how fast it rolls, pitches and turns
    gravity: Tensor  # 3: which way is down, as the body feels it
    joint_positions: Tensor  # away from the resting pose
    joint_speeds: Tensor
    feet_down: Tensor  # 1 for each foot or wheel on the ground, else 0
    distances: Tensor  # 16 beams all around, up to 4 m. The first points ahead, then anticlockwise
    flag: Tensor  # 2: how many metres ahead and to the left the flag is. 0 if there is none


SURROUNDINGS = tuple(f.name for f in fields(Surroundings))


class Source:
    """Python text that has been read, with mistakes explained by line number."""

    def __init__(self, text: str, label: str):
        self.text, self.label = text, label
        self._file = f"<{label}>"
        linecache.cache[self._file] = (len(text), None, text.splitlines(True), self._file)
        self.names: dict[str, Any] = {"__name__": label, "torch": torch, "math": math}
        try:
            exec(compile(text, self._file, "exec"), self.names)  # noqa: S102 - this is the feature
        except SyntaxError as e:
            raise ProgramError(f"Line {e.lineno} of {label}: {e.msg}.") from None
        except Exception as e:  # noqa: BLE001 - your code can fail in any way
            raise self.explain(e) from None

    def explain(self, error: Exception) -> ProgramError:
        lines = [
            f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename == self._file
        ]
        where = f"Line {lines[-1]} of {self.label}" if lines else self.label
        text = f"there is nothing called {error}" if isinstance(error, KeyError) else str(error)
        return ProgramError(f"{where}: {text or type(error).__name__}")

    def call(self, name: str, *args: Any) -> Any:
        try:
            return self.names[name](*args)
        except ProgramError:
            raise
        except Exception as e:  # noqa: BLE001 - your code can fail in any way
            raise self.explain(e) from None


class Sensor:
    """One of your own senses. A brain feels it under the sensor's name."""

    def __init__(self, name: str, text: str):
        self.name, self.text = name, text
        self._source = Source(text, f"sensor '{name}'")
        names = self._source.names.get("NAMES")
        if not callable(self._source.names.get("read")):
            raise ProgramError(f"The sensor '{name}' needs a function: def read(world):")
        if not isinstance(names, (list, tuple)) or not 0 < len(names) <= MAX_NUMBERS:
            raise ProgramError(
                f'The sensor \'{name}\' needs a list like NAMES = ["left", "right"].'
            )
        self.names = tuple(str(n) for n in names)

    @property
    def size(self) -> int:
        return len(self.names)

    def read(self, world: Surroundings) -> Tensor:
        value = self._source.call("read", world)
        wanted = (world.gravity.shape[0], self.size)
        if not isinstance(value, Tensor) or tuple(value.shape) != wanted:
            got = tuple(value.shape) if isinstance(value, Tensor) else type(value).__name__
            raise ProgramError(
                f"The sensor '{self.name}' must return a tensor shaped {wanted}: one row for each robot "
                f"and one column for each name. It returned {got}."
            )
        value = value.to(torch.float32)
        if not torch.isfinite(value).all():
            raise ProgramError(f"The sensor '{self.name}' gave a number that isn't finite.")
        return value


@dataclass
class Moment(Surroundings):
    """What a reward can look at: all a sensor can, what was asked, and what the brain just did."""

    command: Tensor
    action: Tensor


class Reward:
    """Points of your own, given in training only."""

    def __init__(self, name: str, text: str):
        self.name = name
        self._source = Source(text, f"reward '{name}'")
        self.weight = self._source.names.get("WEIGHT")
        if not callable(self._source.names.get("reward")):
            raise ProgramError(f"The reward '{name}' needs a function: def reward(world):")
        if type(self.weight) not in (int, float) or not math.isfinite(self.weight):
            raise ProgramError(f"The reward '{name}' needs a line like WEIGHT = 1.0.")

    def __deepcopy__(self, _: Any) -> "Reward":
        return self  # the training library copies its settings, but code can't be copied

    def give(self, moment: Moment) -> Tensor:
        points = self._source.call("reward", moment)
        robots = moment.gravity.shape[0]
        if not isinstance(points, Tensor) or tuple(points.shape) != (robots,):
            got = tuple(points.shape) if isinstance(points, Tensor) else type(points).__name__
            raise ProgramError(
                f"The reward '{self.name}' must return one number for each robot, shaped ({robots},). It returned {got}."
            )
        if not torch.isfinite(points).all():
            raise ProgramError(f"The reward '{self.name}' gave a number that isn't finite.")
        return points.to(torch.float32)


class CodeBrain:
    """A brain written in Python, by you or by the block compiler."""

    def __init__(self, text: str, motors: int, label: str = "your code", sensors=()):
        self.text, self.motors, self.label = text, motors, label
        self.sensors: tuple[Sensor, ...] = tuple(sensors)
        self._source = Source(text, label)
        self.for_all = callable(self._source.names.get("act_all"))
        if not self.for_all and not callable(self._source.names.get("act")):
            raise ProgramError(f"{label} needs a function: def act(senses, memory):")
        self._memory: Any = None

    def _fresh(self, n: int, device) -> Any:
        if not self.for_all:
            return [{} for _ in range(n)]
        if "init_memory" not in self._source.names:
            return {}
        memory = self._source.call("init_memory", n, device)
        for name, value in memory.items() if isinstance(memory, dict) else [("memory", None)]:
            if not isinstance(value, Tensor) or value.ndim == 0 or value.shape[0] != n:
                raise ProgramError(
                    f"{self.label}: init_memory must give a dictionary of tensors with one row per robot, "
                    f"but '{name}' isn't."
                )
        return memory

    def reset(self, env_ids: Tensor | None = None) -> None:
        if env_ids is None or self._memory is None:
            self._memory = None
        elif not self.for_all:
            for i in torch.as_tensor(env_ids).tolist():
                self._memory[i] = {}
        elif self._memory:
            some = next(iter(self._memory.values()))
            fresh = self._fresh(some.shape[0], some.device)
            for name, value in fresh.items():
                self._memory[name] = self._memory[name].clone()
                self._memory[name][env_ids] = value[env_ids]

    def act(self, obs: Observation) -> Tensor:
        some = obs["gravity"]
        n = some.shape[0]
        if self._memory is None:
            self._memory = self._fresh(n, some.device)
        if self.for_all:
            action = self._source.call("act_all", dict(obs), self._memory)
            if not isinstance(action, Tensor):
                raise ProgramError(f"{self.label}: act_all must return a tensor.")
            return action.to(torch.float32)
        rows = []
        for i in range(n):
            senses = {k: v[i].tolist() for k, v in obs.items()}
            row = self._source.call("act", senses, self._memory[i])
            try:
                row = [float(x) for x in row]
            except (TypeError, ValueError):
                raise ProgramError(f"{self.label}: act must return a list of numbers.") from None
            if len(row) != self.motors:
                raise ProgramError(
                    f"{self.label}: act must return {self.motors} numbers, one for each motor. "
                    f"It returned {len(row)}."
                )
            rows.append(row)
        return torch.tensor(rows, dtype=torch.float32, device=some.device)


def example_senses(
    sizes: dict[str, int], n: int, seed: int = 0, spread: float = 1.0
) -> Observation:
    made = torch.Generator().manual_seed(seed)
    return {k: spread * torch.randn(n, size, generator=made) for k, size in sizes.items()}


def check_brain(brain: CodeBrain, sizes: dict[str, int], training: bool = False) -> None:
    """Try a brain on made-up senses before it is used. Raises ProgramError at the first problem.

    For training it must also handle many robots at once without mixing them up.
    """
    if training and not brain.for_all:
        raise ProgramError(
            f"{brain.label} steers one robot at a time, which is too slow for training. "
            "Write act_all(senses, memory) to use it as an instinct."
        )
    sizes = sizes | {s.name: s.size for s in brain.sensors}
    for n in (1, 2, 64) if training else (1,):
        for spread in (0.0, 1.0, 100.0):
            brain.reset()
            for step in range(3):
                action = brain.act(example_senses(sizes, n, step, spread))
                if tuple(action.shape) != (n, brain.motors):
                    raise ProgramError(
                        f"{brain.label} must give a tensor shaped ({n}, {brain.motors}) for {n} robots, "
                        f"but gave {tuple(action.shape)}."
                    )
                if not torch.isfinite(action).all():
                    raise ProgramError(f"{brain.label} gave a number that isn't finite.")
    if not training:
        brain.reset()
        return
    n = 8
    brain.reset()
    together = [brain.act(example_senses(sizes, n, step)) for step in range(5)]
    for robot in (0, n - 1):
        brain.reset()
        for step, both in enumerate(together):
            alone = {k: v[robot : robot + 1] for k, v in example_senses(sizes, n, step).items()}
            if not torch.allclose(brain.act(alone)[0], both[robot], atol=1e-4):
                raise ProgramError(
                    f"{brain.label} mixes robots up: one robot's senses change another's."
                )
    brain.reset()
    for step in range(5):
        brain.act(example_senses(sizes, n, step))
    brain.reset(torch.tensor([3]))
    after = brain.act(example_senses(sizes, n, 0))
    brain.reset()
    new = brain.act(example_senses(sizes, n, 0))
    if not torch.allclose(after[3], new[3], atol=1e-4):
        raise ProgramError(f"{brain.label} still remembers things after a robot restarts.")
    brain.reset()


def example_surroundings(n: int, joints: int, feet: int, seed: int = 0) -> Surroundings:
    made = torch.Generator().manual_seed(seed)
    sizes = dict.fromkeys(SURROUNDINGS, 3) | {
        "joint_positions": joints,
        "joint_speeds": joints,
        "feet_down": feet,
        "distances": BEAMS,
        "flag": 2,
    }
    values = {k: torch.randn(n, size, generator=made) for k, size in sizes.items()}
    values["distances"] = 4 * torch.rand(n, BEAMS, generator=made)
    values["feet_down"] = (values["feet_down"] > 0).float()
    return Surroundings(**values)


def check_sensor(sensor: Sensor, joints: int, feet: int) -> None:
    n = 8
    everyone = example_surroundings(n, joints, feet)
    together = sensor.read(everyone)
    alone = sensor.read(Surroundings(**{k: getattr(everyone, k)[2:3] for k in SURROUNDINGS}))
    if "rand" not in sensor.text and not torch.allclose(alone[0], together[2], atol=1e-4):
        raise ProgramError(f"The sensor '{sensor.name}' mixes robots up.")


def check_reward(reward: Reward, joints: int, feet: int, motors: int) -> None:
    """Try a reward on made-up moments. Robots must not affect each other's points."""
    world = example_surroundings(4, joints, feet)
    n = world.gravity.shape[0]
    made = torch.Generator().manual_seed(1)
    values = {f: getattr(world, f) for f in SURROUNDINGS}
    values |= {
        "command": torch.randn(n, 3, generator=made),
        "action": torch.randn(n, motors, generator=made),
    }
    points = reward.give(Moment(**values))
    alone = reward.give(Moment(**{k: v[:1] for k, v in values.items()}))
    if not torch.allclose(points[:1], alone, atol=1e-4):
        raise ProgramError(
            f"The reward '{reward.name}' mixes robots up: one robot's points depend on the others."
        )
