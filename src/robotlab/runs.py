"""Training settings, and the folder each run writes so that it can be checked and repeated."""

import dataclasses
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Self

from .physics import physics_hash
from .robots import load_robot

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


GOALS = (
    Goal(
        "obey",
        "Follow commands",
        "Points for moving at the speed and direction you ask for.",
        "Multiplies the track_linear_velocity and track_angular_velocity reward weights",
        0.25, 3, 0.25, 1, "x",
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
        0, 4, 0.5, 1, "x",
    ),
    Goal(
        "pushes",
        "Random shoves",
        "How hard it gets bumped while practising. Shoves teach balance but make learning harder.",
        "Scales the velocity_range of the push_robot event",
        0, 2, 0.25, 1, "x",
    ),
)  # fmt: skip


class ConfigError(Exception):
    """A setting is wrong. The message is safe to show to a beginner."""


@dataclass(frozen=True)
class TrainConfig:
    name: str = "walk"
    robot: str = "unitree_go1"
    seed: int = 0
    robots: int = 4096
    steps: int = 30_000_000
    save_every: int = 25
    goals: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "goals", _checked_goals(self.goals))
        for f in dataclasses.fields(self):
            if f.name == "goals":
                continue
            value = getattr(self, f.name)
            if type(value) is not f.type:
                kind = "a whole number" if f.type is int else "text"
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
            load_robot(self.robot)
        except Exception as e:
            raise ConfigError(f"There is no robot called '{self.robot}'.") from e

    @property
    def rounds(self) -> int:
        return math.ceil(self.steps / (self.robots * STEPS_PER_ROUND))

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
        return cls(**values)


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
    write_json(run / "config.json", dataclasses.asdict(config))
    set_status(run, "starting")
    return run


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
            ["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True, check=True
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
