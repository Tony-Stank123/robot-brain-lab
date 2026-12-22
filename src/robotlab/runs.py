"""Training settings, and the folder each run writes so that it can be checked and repeated."""

import dataclasses
import importlib.metadata
import json
import math
import platform
import re
import subprocess
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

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

    def __post_init__(self):
        for f in dataclasses.fields(self):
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


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf8")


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
    write_json(run / "manifest.json", _manifest(config))
    set_status(run, "running")
    return run


class MetricsFile:
    """One line of JSON per round of training."""

    def __init__(self, path: Path):
        self._file = path.open("w", encoding="utf8")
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
