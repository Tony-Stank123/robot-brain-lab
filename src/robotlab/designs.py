"""Brains you design yourself: block drawings and code. Each is one JSON file in `brains/`."""

import ast
import json
import re
from pathlib import Path
from typing import Any

from .blocks import compile_blocks
from .programs import CodeBrain, ProgramError, Sensor, check_brain
from .robots import load_robot
from .runs import write_json

BRAINS, SENSORS, REWARDS = Path("brains"), Path("sensors"), Path("rewards")
EXAMPLES = Path(__file__).parent / "examples"
SAFE_NAME = re.compile(r"[A-Za-z0-9][\w \-]{0,39}")
FORMAT = "robotlab/design"


def checked_name(name: str) -> str:
    if not SAFE_NAME.fullmatch(name):
        raise ProgramError("Use letters, numbers, spaces, - and _ in the name (40 at most).")
    return name


def _text(yours: Path, kind: str, name: str) -> str:
    """Yours come first, then the examples."""
    for folder in (yours, EXAMPLES / f"{kind}s"):
        file = folder / f"{checked_name(name)}.py"
        if file.exists():
            return file.read_text(encoding="utf8")
    raise ProgramError(f"There is no {kind} called '{name}'.")


def _names(yours: Path, kind: str) -> list[str]:
    found = {f.stem for folder in (yours, EXAMPLES / f"{kind}s") for f in folder.glob("*.py")}
    return sorted(n for n in found if SAFE_NAME.fullmatch(n))


def sensor_text(name: str) -> str:
    return _text(SENSORS, "sensor", name)


def sensor_names() -> list[str]:
    return _names(SENSORS, "sensor")


def reward_text(name: str) -> str:
    return _text(REWARDS, "reward", name)


def reward_names() -> list[str]:
    return _names(REWARDS, "reward")


def labels(text: str) -> tuple[str, ...]:
    """The NAMES in a sensor's text, read without running it."""
    try:
        for line in ast.parse(text).body:
            if isinstance(line, ast.Assign) and getattr(line.targets[0], "id", "") == "NAMES":
                return tuple(str(n) for n in ast.literal_eval(line.value))
    except (SyntaxError, ValueError, TypeError):
        pass
    raise ProgramError('A sensor needs a line like NAMES = ["left", "right"].')


def checked_design(design: Any) -> dict[str, Any]:
    """Keep only what a design may contain. Nothing in it is run here."""
    try:
        clean = {
            "format": FORMAT,
            "version": 1,
            "name": checked_name(str(design["name"])),
            "robot": str(design["robot"]),
            "kind": design["kind"],
            "sensors": {checked_name(str(k)): str(v) for k, v in design.get("sensors", {}).items()},
        }
        if clean["kind"] == "blocks":
            clean["blocks"] = design["blocks"]
        elif clean["kind"] == "code":
            clean["code"] = str(design["code"])
        else:
            raise ProgramError("A design is made of blocks or code.")
    except (KeyError, TypeError, AttributeError) as e:
        raise ProgramError(f"This isn't a brain design: {e} is missing or wrong.") from None
    load_robot(clean["robot"])
    return clean


def read_design(path: Path) -> dict[str, Any]:
    try:
        return checked_design(json.loads(Path(path).read_text(encoding="utf8")))
    except json.JSONDecodeError as e:
        raise ProgramError(f"{Path(path).name} isn't a brain design: {e}") from None


def save_design(design: dict[str, Any], folder: Path = BRAINS) -> Path:
    clean = checked_design(design)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{clean['name']}.json"
    write_json(path, clean)
    return path


def design_code(design: dict[str, Any]) -> str:
    """The Python that runs. For blocks this is what "Show me the code" shows. Runs none of it."""
    if design["kind"] == "code":
        return design["code"]
    names = {n: labels(text) for n, text in design["sensors"].items()}
    return compile_blocks(design["blocks"], design["robot"], names)


def design_brain(design: dict[str, Any]) -> CodeBrain:
    sensors = [Sensor(n, text) for n, text in design["sensors"].items()]
    motors = len(load_robot(design["robot"]).motors)
    return CodeBrain(design_code(design), motors, design["name"], sensors)


def as_instinct(design: dict[str, Any]) -> dict[str, Any]:
    """What a hybrid keeps of its instinct. Raises ProgramError if it can't be used for training."""
    check_brain(design_brain(design), load_robot(design["robot"]).senses, training=True)
    return {"name": design["name"], "code": design_code(design), "sensors": design["sensors"]}
