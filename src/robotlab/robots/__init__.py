"""Robots by name. Version 1 ships one: the Unitree Go1."""

from .base import Robot
from .go1 import GO1

_ROBOTS = {GO1.id: GO1}


def load_robot(name: str) -> Robot:
    try:
        return _ROBOTS[name]
    except KeyError:
        raise ValueError(f"Unknown robot {name!r}. Available: {', '.join(_ROBOTS)}") from None


__all__ = ["Robot", "load_robot"]
