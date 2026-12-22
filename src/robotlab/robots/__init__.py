"""Machines by name: the ones that ship with the app, and yours from the `machines` folder."""

from functools import lru_cache
from pathlib import Path

from .base import Robot
from .folder import MachineError, load_folder
from .go1 import GO1

HERE = Path(__file__).parent
YOURS = Path("machines")
_SHIPPED = (GO1.id, "drone", "rover")


@lru_cache
def _shipped(name: str) -> Robot:
    return GO1 if name == GO1.id else load_folder(HERE / name)


def robot_names() -> list[str]:
    yours = sorted(f.parent.name for f in YOURS.glob("*/machine.toml"))
    return [*_SHIPPED, *(n for n in yours if n not in _SHIPPED)]


def load_robot(name: str) -> Robot:
    if name in _SHIPPED:
        return _shipped(name)
    if name not in robot_names():
        raise ValueError(f"Unknown robot {name!r}. Available: {', '.join(robot_names())}")
    return load_folder(YOURS / name)


__all__ = ["MachineError", "Robot", "load_folder", "load_robot", "robot_names"]
