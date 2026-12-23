"""Training settings, and the folder each run writes so that it can be checked and repeated."""

import csv
import dataclasses
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Self

from .physics import physics_hash
from .robots import load_robot
from .worlds import PRESETS, World

EXAMPLES = Path(__file__).parent / "examples" / "runs"  # real runs that come with the app
STEPS_PER_ROUND = 24  # decisions each robot makes before the brain is improved
_PACKAGES = [
    "robotlab",
    "mjlab",
    "mujoco",
    "mujoco-warp",
    "warp-lang",
    "rsl-rl-lib",
    "torch",
    "numpy",
]


@dataclass(frozen=True)
class Goal:
    """One thing you can ask of the robot in training. The app draws a slider for each."""

    name: str
    plain: str
    help: str
    technical: str  # shown on hover
    min: float
    max: float
    step: float
    default: float
    unit: str
    only: str = ""  # the one kind of machine it makes sense for
    task: str = ""  # the one task it belongs to


GOALS = (
    Goal(
        "obey",
        "Follow commands",
        "Points for moving at the speed and direction you ask for.",
        "Multiplies the track_linear_velocity and track_angular_velocity reward weights",
        0.25, 3, 0.25, 1, "x", task="steer",
    ),
    Goal(
        "smooth",
        "Move smoothly",
        "Takes points away for jerky movements. Above 1x, the rest is added once it can walk.",
        "Multiplies the action_rate_l2 penalty weight",
        0, 4, 0.5, 1, "x",
    ),
    Goal(
        "high_steps",
        "Lift the feet",
        "Takes points away for dragging its feet. Above 1x, the rest is added once it can walk.",
        "Multiplies the foot_clearance and foot_swing_height penalty weights (target 10 cm)",
        0, 4, 0.5, 1, "x", "legs",
    ),
    Goal(
        "pushes",
        "Random shoves",
        "How hard it gets bumped while practising. Shoves teach balance but make learning harder.",
        "Scales the velocity_range of the push_robot event",
        0, 2, 0.25, 1, "x",
    ),
    Goal(
        "hurry",
        "Reward being fast",
        "The sooner it arrives, the bigger the bonus, and every second on the way costs points.",
        "Scales the time-dependent part of the 'arrived' reward and the 'dawdling' penalty",
        0, 3, 0.25, 1, "x", task="flag",
    ),
    Goal(
        "punish",
        "Punish failures",
        "Points lost for falling, crashing or running out of time. Too much makes it afraid to try.",
        "Multiplies the 'failed' penalty at the end of a try",
        0, 3, 0.25, 1, "x", task="flag",
    ),
)  # fmt: skip


TASKS = ("steer", "flag")  # go where you steer it, or find its own way to the flag
WALKER = "walker"  # start from the machine's pre-trained brain
_OURS = Path(__file__).parent / "examples" / "sensors"
FLAG_SENSES = {n: (_OURS / f"{n}.py").read_text(encoding="utf8") for n in ("flag", "feelers")}


class ConfigError(Exception):
    """A setting is wrong. The message is safe to show to a beginner."""


@dataclass(frozen=True)
class TrainConfig:
    name: str = "walk"
    robot: str = "unitree_go1"
    task: str = "steer"
    seed: int = 0
    robots: int = 4096
    steps: int = 30_000_000
    save_every: int = 25
    goals: dict[str, float] = field(default_factory=dict)
    # Extra senses. Sensors and instincts are saved as full text, so a run can always be repeated.
    rhythm: float = 0.0  # a clock ticking this many times a second. 0 means none
    memory: int = 0  # how many past moments the brain can still feel
    sensors: dict[str, str] = field(default_factory=dict)  # name: Python text
    instinct: dict[str, Any] = field(default_factory=dict)  # makes a hybrid: name, code, sensors
    correction: float = 0.5  # how strongly a hybrid's network can change its instinct
    real_senses: bool = False  # leave out body_velocity, which a real robot can't feel
    world: dict[str, Any] = field(default_factory=dict)  # obstacles, as in worlds.py
    injury: str = ""  # a limb that is limp, or "any"
    rewards: dict[str, str] = field(default_factory=dict)  # points of your own, name: Python text
    expert: dict[str, Any] = field(default_factory=dict)  # any number in the task or the learning
    start_from: str = ""  # a run whose brain is trained further, or "walker"

    def __post_init__(self):
        object.__setattr__(self, "goals", _checked_goals(self.goals))
        for f in dataclasses.fields(self):
            if f.name == "goals":
                continue
            value, wanted = getattr(self, f.name), getattr(f.type, "__origin__", f.type)
            if wanted is float and type(value) is int:
                object.__setattr__(self, f.name, float(value))
            elif type(value) is not wanted:
                kind = _KINDS[wanted]
                raise ConfigError(f"'{f.name}' must be {kind}, but it is {value!r}.")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", self.name):
            raise ConfigError("'name' may only use letters, digits, - and _ (40 at most).")
        for name, least in {
            "seed": 0,
            "robots": 1,
            "save_every": 1,
            "steps": self.robots * STEPS_PER_ROUND,
        }.items():
            if getattr(self, name) < least:
                raise ConfigError(f"'{name}' must be at least {least:,}.")
        try:
            robot = load_robot(self.robot)
        except Exception as e:
            raise ConfigError(f"There is no robot called '{self.robot}'.") from e
        if self.injury and self.injury not in (*robot.limbs, "any"):
            raise ConfigError(f"'injury' must be one of: {', '.join(robot.limbs)}, any.")
        if not 0 <= self.rhythm <= 10:
            raise ConfigError("'rhythm' must be from 0 to 10 times a second.")
        if not 0 <= self.memory <= 10:
            raise ConfigError("'memory' must be from 0 to 10 moments.")
        if not 0 < self.correction <= 2:
            raise ConfigError("'correction' must be more than 0, and 2 at most.")
        world = World.from_dict(self.world)  # raises a WorldError in plain words
        if self.task not in TASKS:
            raise ConfigError(f"'task' must be one of: {', '.join(TASKS)}.")
        if self.task == "flag":
            if world.flag is None:
                raise ConfigError(
                    "Place a flag in the world first, so that there is something to reach."
                )
            object.__setattr__(self, "sensors", FLAG_SENSES | self.sensors)

    @property
    def rounds(self) -> int:
        return math.ceil(self.steps / (self.robots * STEPS_PER_ROUND))

    @property
    def extras(self) -> dict[str, Any]:
        """What the brain has besides its network. See `learned.Extras`."""
        found: dict[str, Any] = {}
        if self.rhythm:
            found["rhythm"] = self.rhythm
        if self.memory:
            senses = dict(load_robot(self.robot).senses)
            if self.real_senses:
                del senses["body_velocity"]
            found["memory"] = {"moments": self.memory, "senses": senses}
        if self.sensors:
            found["sensors"] = self.sensors
        if self.instinct:
            found |= {"instinct": self.instinct, "scale": self.correction}
        return found

    @property
    def needs_beams(self) -> bool:
        texts = [
            *self.sensors.values(),
            *self.rewards.values(),
            *self.instinct.get("sensors", {}).values(),
        ]
        return any("distances" in t for t in texts)

    @classmethod
    def load(cls, path: str | Path) -> "TrainConfig":
        try:
            values = tomllib.loads(Path(path).read_text(encoding="utf8"))
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ConfigError(f"Can't read {path}: {e}") from e
        known = {f.name for f in dataclasses.fields(cls)}
        if unknown := values.keys() - known:
            raise ConfigError(
                f"Unknown setting {', '.join(sorted(unknown))}. Known settings: {', '.join(sorted(known))}."
            )
        return cls(**filled_in(values, Path(path).parent))


_KINDS = {
    int: "a whole number",
    float: "a number",
    str: "text",
    bool: "true or false",
    dict: "a table",
}


def filled_in(values: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Settings files name sensors, worlds and instincts. Runs keep what is in them."""
    from . import designs

    if isinstance(names := values.get("sensors"), list):
        values["sensors"] = {n: designs.sensor_text(n) for n in names}
    if isinstance(names := values.get("rewards"), list):
        values["rewards"] = {n: designs.reward_text(n) for n in names}
    if isinstance(name := values.get("instinct"), str) and name:
        file = next((f for f in (folder / name, Path(name)) if f.exists()), None)
        if file is None:
            raise ConfigError(f"There is no instinct file {name}.")
        values["instinct"] = designs.as_instinct(designs.read_design(file))
    if isinstance(name := values.get("world"), str):
        saved = Path("worlds") / f"{name}.json"
        if name not in PRESETS and not saved.exists():
            raise ConfigError(f"There is no world called '{name}'.")
        values["world"] = (PRESETS[name] if name in PRESETS else World.load(saved)).to_dict()
    return values


def _checked_goals(goals: Any) -> dict[str, float]:
    known = {g.name: g for g in GOALS}
    if not isinstance(goals, dict) or goals.keys() - known:
        raise ConfigError(f"'goals' may only contain {', '.join(known)}, but it is {goals!r}.")
    for name, value in goals.items():
        g = known[name]
        if type(value) not in (int, float) or not g.min <= value <= g.max:
            raise ConfigError(f"The goal '{name}' must be from {g.min} to {g.max}, not {value!r}.")
    return {g.name: goals.get(g.name, g.default) for g in GOALS}


def replace_file(new: Path, target: Path) -> None:
    """Swap a finished file into place, so nobody ever reads half of one."""
    for attempt in range(50):
        try:
            os.replace(new, target)
            return
        except PermissionError:  # Windows: someone is reading the old one right now
            if attempt == 49:
                raise
            time.sleep(0.02)


def write_json(path: Path, value: Any) -> None:
    new = path.with_name(path.name + ".new")
    new.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf8")
    replace_file(new, path)


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read a file with one JSON object per line. A last line cut short by a crash is ignored."""
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                break
    return rows


def as_csv(rows: list[dict[str, Any]]) -> str:
    """A table that opens anywhere. Columns appear in the order they were first logged."""
    text = io.StringIO(newline="")
    writer = csv.DictWriter(
        text, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


class TrainingLock:
    """Allows one training at a time. The system releases it even if the program crashes."""

    _FAR = 1 << 30  # lock a byte far past the text, so that others can still read the name

    def __init__(self, folder: Path, name: str):
        self.path, self.name = Path(folder) / "training.lock", name

    def __enter__(self) -> Self:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a+", encoding="utf8")
        for attempt in range(10):  # someone may just be checking whether it is free
            try:
                self._lock(True)
                break
            except OSError:
                if attempt == 9:
                    self._file.close()
                    raise RuntimeError(
                        f"Another training run is already going: {self.path.read_text('utf8')}"
                    ) from None
                time.sleep(0.05)
        if self.name:
            self._file.truncate(0)
            self._file.write(self.name)
            self._file.flush()
        return self

    def __exit__(self, *_: object) -> None:
        self._lock(False)
        self._file.close()

    def _lock(self, on: bool) -> None:
        if os.name == "nt":
            import msvcrt

            os.lseek(self._file.fileno(), self._FAR, os.SEEK_SET)
            msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK if on else msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB if on else fcntl.LOCK_UN)


def training_now(folder: Path) -> str | None:
    """The name of the run being trained right now, by the app or the command line."""
    lock = TrainingLock(folder, "")
    if not lock.path.exists():
        return None
    try:
        with lock:
            return None
    except RuntimeError:
        return lock.path.read_text("utf8")


def set_status(run: Path, state: str, reason: str = "") -> None:
    write_json(run / "status.json", {"state": state, "reason": reason, "time": _now()})


def new_run(config: TrainConfig, folder: Path) -> Path:
    stem = f"{datetime.now():%Y-%m-%d_%H%M%S}_{config.name}_s{config.seed}"
    for n in range(100):
        run = Path(folder) / (f"{stem}_{n}" if n else stem)
        try:
            run.mkdir(parents=True)
            break
        except FileExistsError:
            continue
    (run / "checkpoints").mkdir()
    if config.start_from:
        try:
            _copy_start(config, Path(folder), run)
        except ConfigError:
            shutil.rmtree(run)
            raise
    write_json(run / "config.json", dataclasses.asdict(config))
    set_status(run, "starting")
    return run


def _copy_start(config: TrainConfig, folder: Path, run: Path) -> None:
    if config.start_from == WALKER:
        saved, name = load_robot(config.robot).pretrained_path, "start_brain.pt"
    else:
        earlier = folder / config.start_from
        saved, name = earlier / "resume.pt", "start.pt"
        if saved.exists():
            before = load_config(earlier)
            if (before.task, before.extras, before.real_senses) != (
                config.task, config.extras, config.real_senses,
            ):  # fmt: skip
                saved, name = earlier / "brain.pt", "start_brain.pt"  # new senses need a new critic
    if not saved.exists():
        raise ConfigError(f"There is nothing to continue from in {config.start_from}.")
    shutil.copyfile(saved, run / name)


def load_config(run: Path) -> TrainConfig:
    return TrainConfig(**json.loads((run / "config.json").read_text(encoding="utf8")))


def write_manifest(run: Path) -> None:
    write_json(run / "manifest.json", _manifest(load_config(run)))


class MetricsFile:
    """One line of JSON per round of training."""

    def __init__(self, path: Path, keep_rounds: int = 0):
        rows = [r for r in read_rows(path) if r["round"] < keep_rounds]
        self._file = path.open("w", encoding="utf8")
        self._file.writelines(json.dumps(r) + "\n" for r in rows)
        self.row: dict[str, Any] = {}

    def add(self, name: str, value: float, round_: int) -> None:
        if self.row and self.row["round"] != round_:
            self.flush()
        self.row.setdefault("round", round_)
        value = float(value)
        self.row[name] = value if math.isfinite(value) else None

    def flush(self) -> None:
        if self.row:
            self._file.write(json.dumps(self.row) + "\n")
            self._file.flush()
        self.row = {}

    def close(self) -> None:
        self.flush()
        self._file.close()


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _manifest(config: TrainConfig) -> dict[str, Any]:
    import torch

    gpu = torch.cuda.is_available()
    return {
        "started": _now(),
        "commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain")),
        "packages": {p: _version(p) for p in _PACKAGES},
        "python": platform.python_version(),
        "system": platform.platform(),
        "gpu": torch.cuda.get_device_name() if gpu else None,
        "gpu_memory_mb": torch.cuda.get_device_properties(0).total_memory // 2**20 if gpu else None,
        "physics": physics_hash(load_robot(config.robot).build_model()),
    }
