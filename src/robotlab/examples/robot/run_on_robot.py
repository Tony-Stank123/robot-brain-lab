"""Run this brain on a real machine. Needs Python and numpy. Read README.md before you power anything.

1. Fill in the class MyRobot with your machine's own library.
2. Try it with the machine hanging in the air or on a stand:  python run_on_robot.py --dry-run
3. Only then:  python run_on_robot.py --forward 0.2 --seconds 5
"""

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).parent


class MyRobot:
    """The link to your hardware. Every list is in the order given in deploy.json."""

    def read(self) -> dict:
        """The newest measurements, as plain lists or numpy arrays:

        gravity          3 numbers, which way is down as the body feels it. Upright is (0, 0, -1)
        body_rotation    3 numbers, turning speed in rad/s: roll, pitch, yaw
        joint_positions  radians, measured from the model's own zero, not from the resting pose
        joint_speeds     radians a second
        body_velocity    m/s forward, left, up. Only if deploy.json lists it, and you can estimate it
        height           metres above the ground. Only for machines that fly
        age              seconds since these were measured
        """
        raise NotImplementedError("Fill in read() for your machine.")

    def send(self, commands: np.ndarray, strength: float) -> None:
        """Pass one command to each motor. deploy.json says what a command means, and how stiff to be.

        `strength` grows from 0 to 1 while starting. Multiply stiffness and damping by it.
        """
        raise NotImplementedError("Fill in send() for your machine.")

    def stop(self) -> None:
        """Make the machine safe: usually damping only, or motors off. Called however the program ends."""
        raise NotImplementedError("Fill in stop() for your machine.")

    def stop_pressed(self) -> bool:
        """True if someone pressed your stop button. You must have one that works without this program too."""
        raise NotImplementedError("Fill in stop_pressed() for your machine.")


class Stopped(Exception):
    """A safety rule ended the run."""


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
        self.net = np.load(Path(folder) / "policy.npz") if a["network"] else None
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
        senses["joint_positions"] = senses["joint_positions"] - self.rest
        senses["last_action"] = self.last_action
        senses["command"] = np.asarray(command, dtype=float)
        if "height" in senses:
            senses["height_error"] = np.array([target_height - float(senses["height"])])
        for name, code in self.sensors.items():
            senses[name] = code.read(senses)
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


def check(measured: dict, most_tilt: float, oldest: float) -> None:
    """Refuse to go on if the machine is tipping over, or the measurements can't be trusted."""
    for name, value in measured.items():
        if not np.isfinite(np.asarray(value, dtype=float)).all():
            raise Stopped(f"The measurement {name} isn't a finite number.")
    if measured.get("age", 0) > oldest:
        raise Stopped(f"The newest measurements are {measured['age']:.2f} s old.")
    down = np.asarray(measured["gravity"], dtype=float)
    tilt = math.degrees(math.acos(float(np.clip(-down[2] / np.linalg.norm(down), -1, 1))))
    if tilt > most_tilt:
        raise Stopped(f"It leans {tilt:.0f} degrees, more than {most_tilt:.0f}.")


def run(robot, brain: Brain, command, seconds: float, clock=time, height: float = 1.0) -> str:
    """Start gently, then follow `command` (forward m/s, left m/s, turning rad/s). Returns why it ended."""
    safe, step = brain.about["safety"], brain.about["seconds_per_decision"]
    command = np.clip(command, -np.array(safe["command_limits"]), safe["command_limits"])
    late = 0
    try:
        brain.reset()
        warm_up = 0.0 if brain.about["kind"] == "rotors" else safe["start_seconds"]
        for i in range(round(warm_up / step)):  # move slowly to the resting pose. Hold it up
            check(robot.read(), safe["most_tilt"], safe["oldest_measurement"])
            if robot.stop_pressed():
                return "The stop button was pressed."
            robot.send(np.clip(brain.offset, brain.low, brain.high), (i + 1) * step / warm_up)
            clock.sleep(step)
        due = clock.monotonic()
        for i in range(round(seconds / step)):
            if robot.stop_pressed():
                return "The stop button was pressed."
            measured = robot.read()
            check(measured, safe["most_tilt"], safe["oldest_measurement"])
            ease = min(1.0, (i + 1) * step / safe["speed_up_seconds"])
            robot.send(brain.decide(measured, command * ease, height), 1.0)
            due += step
            wait = due - clock.monotonic()
            late = late + 1 if wait < -step else 0
            if late >= 5:
                raise Stopped("This computer can't keep up with 50 decisions a second.")
            if wait > 0:
                clock.sleep(wait)
        return "Finished."
    except Stopped as e:
        return f"Stopped for safety: {e}"
    finally:
        robot.stop()


class DryRun(MyRobot):
    """Reads your machine, but only prints what it would send."""

    def __init__(self, robot: MyRobot):
        self.robot, self.read, self.stop_pressed, self.count = (
            robot,
            robot.read,
            robot.stop_pressed,
            0,
        )

    def send(self, commands: np.ndarray, strength: float) -> None:
        self.count += 1
        if self.count % 25 == 1:
            print(f"strength {strength:.2f}, commands {np.round(commands, 2).tolist()}")

    def stop(self) -> None:
        print("Dry run over. Nothing was sent.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--forward", type=float, default=0.0)
    p.add_argument("--left", type=float, default=0.0)
    p.add_argument("--turn", type=float, default=0.0)
    p.add_argument("--height", type=float, default=1.0, help="only for machines that fly")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    machine = MyRobot()
    if a.dry_run:
        machine = DryRun(machine)
    print(run(machine, Brain(), (a.forward, a.left, a.turn), a.seconds, height=a.height))
