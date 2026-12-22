"""Open any kind of brain from its file."""

from pathlib import Path

from .brains import Brain, RestBrain, StandBrain
from .learned import LearnedBrain
from .robots import load_robot


def rest_brain(robot: str) -> Brain:
    machine = load_robot(robot)
    return (StandBrain if machine.kind == "legs" else RestBrain)(len(machine.motors))


def open_brain(path: str | Path | None, robot: str) -> Brain:
    """No path means the machine's resting brain. Problems are ValueErrors in plain words."""
    if path is None:
        return rest_brain(robot)
    brain = LearnedBrain.load(Path(path))
    made_for = brain.info.get("robot", robot)
    if made_for != robot:
        raise ValueError(f"This brain was made for {made_for}, not {robot}.")
    return brain
