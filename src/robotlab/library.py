"""Open any kind of brain from its file."""

from pathlib import Path
from typing import Any

from .brains import Brain, RestBrain, StandBrain
from .designs import design_brain, read_design
from .learned import SENSE_WORDS, LearnedBrain, read_brain
from .robots import load_robot


def rest_brain(robot: str) -> Brain:
    machine = load_robot(robot)
    return (StandBrain if machine.kind == "legs" else RestBrain)(len(machine.motors))


def open_brain(path: str | Path | None, robot: str) -> Brain:
    """No path means the machine's resting brain. Problems are ValueErrors in plain words."""
    if path is None:
        return rest_brain(robot)
    if Path(path).suffix == ".json":
        design = read_design(Path(path))
        if design["robot"] != robot:
            raise ValueError(f"This brain was made for {design['robot']}, not {robot}.")
        return design_brain(design)
    brain = LearnedBrain.load(Path(path))
    made_for = brain.info.get("robot", robot)
    if made_for != robot:
        raise ValueError(f"This brain was made for {made_for}, not {robot}.")
    return brain


def brain_facts(path: str | Path | None, robot: str) -> dict[str, Any]:
    """What can be said about a brain without running it."""
    if path is None:
        return {"kind": "rest"}
    if Path(path).suffix == ".json":
        design = read_design(Path(path))
        blocks = design.get("blocks") or {"nodes": [], "links": []}
        return {
            "kind": design["kind"],
            "blocks": len(blocks["nodes"]),
            "links": len(blocks["links"]),
            "sensors": list(design["sensors"]),
        }
    contents = read_brain(Path(path))
    layers = [layer["weight"] for layer in contents["layers"]]
    extras = contents.get("extras") or {}
    return {
        "kind": "hybrid" if extras.get("instinct") else "network",
        "instinct": (extras.get("instinct") or {}).get("name", ""),
        "layers": [layers[0].shape[1], *(w.shape[0] for w in layers)],
        "numbers": sum(x.numel() for layer in contents["layers"] for x in layer.values()),
        "senses": [
            [SENSE_WORDS.get(name, f"Your sensor '{name}'"), size]
            for name, size in contents["senses"].items()
        ],
        "steps": contents["info"].get("steps"),
        "seed": contents["info"].get("seed"),
    }
