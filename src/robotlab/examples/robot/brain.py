"""The brain itself: measurements go in, and one command for each motor comes out.

A trained brain is a list of numbers (policy.npz) and the few lines in `network` below. Everything else puts
the measurements in the order and units the network was trained with. Needs numpy, and nothing of Robot Brain Lab.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).parent


class Stopped(Exception):
    """A safety rule ended the run."""


def toward(flag, limits) -> np.ndarray:
    """The command that heads straight for a flag, `flag` being how many metres ahead and to the left it is."""
    bearing = math.atan2(flag[1], flag[0])
    near = min(1.0, math.hypot(*flag) / 0.4)
    forward = limits[0] * max(0.0, math.cos(bearing)) * near
    return np.array([forward, 0.0, np.clip(2 * bearing, -limits[2], limits[2])])


class Brain:
    """The exported brain. Give it measurements and it returns one command for each motor."""

    def __init__(self, folder: Path = HERE):
        self.about = json.loads((Path(folder) / "deploy.json").read_text(encoding="utf8"))
        a = self.about
        self.offset = np.array([m["offset"] for m in a["motors"]])
        self.scale = np.array([m["scale"] for m in a["motors"]])
        self.low = np.array([-np.inf if m["lowest"] is None else m["lowest"] for m in a["motors"]])
        self.high = np.array(
            [np.inf if m["highest"] is None else m["highest"] for m in a["motors"]]
        )
        self.rest = np.array([j["rest"] for j in a["joints"]])
        self.net = None
        if a["network"]:
            with np.load(Path(folder) / "policy.npz") as file:
                self.net = dict(file)  # everything in memory, so that no step waits for the disk
        self.instinct = _Code(folder, a["instinct"]) if a["instinct"] else None
        self.sensors = {n: _Code(folder, file) for n, file in a["sensors"].items()}
        self.reset()

    def reset(self) -> None:
        self.last_action = np.zeros(len(self.offset))
        self.phase = 0.0
        m = self.about["memory"]
        self.past = np.zeros((m["moments"], sum(m["senses"].values())))
        if self.instinct:
            self.instinct.reset()

    def network(self, x: np.ndarray) -> np.ndarray:
        """The whole neural network. Each layer multiplies by its weights, adds its bias, and bends the result."""
        n = self.net
        x = (x - n["mean"]) / n["spread"]
        for i in range(int(n["layers"])):
            x = n[f"weight{i}"] @ x + n[f"bias{i}"]
            if i < int(n["layers"]) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))  # ELU
        return x

    def decide(self, measured: dict, command, target_height: float = 1.0) -> np.ndarray:
        a = self.about
        senses = {k: np.asarray(v, dtype=float) for k, v in measured.items() if k != "age"}
        # Joints that go round and round, such as wheels, have no position worth feeling
        senses["joint_positions"] = (senses["joint_positions"] - self.rest)[a["angles"]]
        senses["last_action"] = self.last_action
        if a["flag"]:  # it finds its own way, whatever you ask for
            command = toward(measured["flag"], a["safety"]["command_limits"])
        senses["command"] = np.asarray(command, dtype=float)
        if "height" in senses:
            senses["height_error"] = np.array([target_height - float(senses["height"])])
        felt = dict(senses)
        for name, code in self.sensors.items():
            senses[name] = code.read(felt)
        if len(self.past):
            now = np.concatenate([senses[n] for n in a["memory"]["senses"]])
            senses["memory"] = self.past.ravel()
            self.past = np.vstack([now, self.past[:-1]])
        if a["rhythm"]:
            angle = 2 * math.pi * self.phase
            senses["rhythm"] = np.array([math.sin(angle), math.cos(angle)])
            self.phase = (self.phase + a["rhythm"] * a["seconds_per_decision"]) % 1
        most = a["strongest_action"]
        if self.instinct:
            senses["instinct"] = np.clip(self.instinct.act(senses, a["robot_senses"]), -most, most)
        if self.net is None:
            action = senses["instinct"]
        else:
            action = self.network(np.concatenate([senses[n] for n in a["senses"]]))
            if self.instinct:
                action = np.clip(senses["instinct"] + a["correction"] * action, -most, most)
        if not np.isfinite(action).all():
            raise Stopped("The brain gave a number that isn't finite.")
        self.last_action = action
        return np.clip(self.offset + self.scale * action, self.low, self.high)


class _Code:
    """An instinct or a sensor written in Python. This is the only part that needs PyTorch."""

    def __init__(self, folder: Path, file: str):
        import torch

        self.torch, self.names = torch, {"torch": torch, "math": math, "__name__": file}
        text = (Path(folder) / file).read_text(encoding="utf8")
        exec(compile(text, file, "exec"), self.names)  # noqa: S102 - the brain's own code
        self.reset()

    def reset(self) -> None:
        make = self.names.get("init_memory")
        self.memory = make(1, "cpu") if make else {}

    def _rows(self, senses: dict) -> dict:
        make = self.torch.as_tensor
        return {
            k: make(np.atleast_1d(v), dtype=self.torch.float32)[None] for k, v in senses.items()
        }

    def act(self, senses: dict, known: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            if "act_all" in self.names:
                rows = {k: v for k, v in self._rows(senses).items() if k in known}
                return self.names["act_all"](rows, self.memory)[0].double().numpy()
            lists = {
                k: [float(x) for x in np.atleast_1d(v)] for k, v in senses.items() if k in known
            }
            return np.array(self.names["act"](lists, self.memory), dtype=float)

    def read(self, senses: dict) -> np.ndarray:
        with self.torch.no_grad():
            return self.names["read"](SimpleNamespace(**self._rows(senses)))[0].double().numpy()
