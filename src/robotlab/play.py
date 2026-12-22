"""Run a simulation in its own process, at real-time speed, so the app can never freeze it (or the reverse)."""

import math
import multiprocessing as mp
import threading
import time
import traceback
from collections.abc import Callable
from multiprocessing.connection import Connection

COMMANDS = ("pause", "resume", "restart")
STEER_LIMITS = (
    1.0,
    1.0,
    0.5,
)  # forward m/s, sideways m/s, turning rad/s: the range used in training
GET_UP_AFTER = 2.0  # seconds on the ground before starting again
STATUS_EVERY = 5  # frames between status messages: 10 per second
_STARTING = {
    "state": "starting",
    "message": "Starting the simulation",
    "paused": False,
    "time": 0.0,
    "brain": None,
    "problem": None,
}


def _describe(sim, paused: bool, speed: float, brain: dict, walking: float, problem) -> dict:
    s = sim.status()
    forward, sideways, turn = sim.command
    if s.fallen:
        state, message = "fallen", f"{sim.robot.name} has fallen over"
    elif (forward or sideways) and brain["learned"] and abs(walking) > 0.1:
        state, message = "walking", f"{sim.robot.name} is walking"
    elif turn and brain["learned"] and not all(s.feet_down):
        state, message = "walking", f"{sim.robot.name} is turning"
    elif all(s.feet_down) and s.tilt_degrees < 5:
        state, message = "standing", f"{sim.robot.name} is standing"
    else:
        state, message = "moving", f"{sim.robot.name} is finding its balance"
    return {
        "state": state,
        "message": message,
        "paused": paused,
        "time": s.time,
        "height": s.height,
        "tilt_degrees": s.tilt_degrees,
        "feet_down": list(s.feet_down),
        "speed": speed,  # 1.0 means real time
        "brain": brain,
        "asked": list(sim.command),
        "walking_speed": walking,  # forward m/s, averaged over about half a second
        "problem": problem,
    }


def _run(robot: str, pipe: Connection) -> None:
    import torch

    from .brains import StandBrain  # imported here: only the child needs the engine
    from .learned import LearnedBrain
    from .robots import load_robot
    from .simulation import Simulation
    from .view import pack_frame

    torch.set_num_threads(1)  # one small brain runs faster without sharing the work
    try:
        sim = Simulation(robot, StandBrain(len(load_robot(robot).motors)))
        brain = {"id": "stand", "label": "Standing rule", "learned": False}
        paused, seq, speed, walking, down_for, problem = False, 0, 1.0, 0.0, 0.0, None
        due = mark = time.perf_counter()
        mark_time = sim.data.time

        def send(with_status: bool) -> None:
            pipe.send(pack_frame(seq, sim))
            if with_status:
                pipe.send(_describe(sim, paused, speed, brain, walking, problem))

        send(True)
        while True:
            changed = False
            while pipe.poll(0.05 if paused else 0):
                (command, value), changed = pipe.recv(), True
                if command == "restart":
                    sim.reset()
                elif command == "steer":
                    sim.command = value
                    continue  # nothing about the timing has changed
                elif command == "brain":
                    try:
                        path = value.pop("path")
                        sim.brain = LearnedBrain.load(path) if path else StandBrain(sim.motors)
                        brain, problem, walking = value, None, 0.0
                        sim.reset()
                    except (OSError, ValueError) as error:
                        problem = f"Could not use '{value['label']}': {error}"
                else:
                    paused = command == "pause"
                due = mark = time.perf_counter()
                mark_time = sim.data.time
            if not paused:
                sim.step()
                walking += (sim.body_velocity()[0] - walking) * 0.04
                down_for = down_for + sim.decision_seconds if sim.status().fallen else 0.0
                if down_for > GET_UP_AFTER:
                    sim.reset()
                    walking = down_for = 0.0
            if changed or not paused:
                seq += 1
                now = time.perf_counter()
                if now - mark >= 1:
                    speed = (sim.data.time - mark_time) / (now - mark)
                    mark, mark_time = now, sim.data.time
                send(changed or seq % STATUS_EVERY == 0)
            if not paused:
                due += sim.decision_seconds
                wait = due - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                elif wait < -0.25:  # too slow to catch up: run slower than real time instead
                    due = time.perf_counter()
    except (BrokenPipeError, EOFError, OSError, KeyboardInterrupt):
        pass  # the app closed
    except Exception as error:  # noqa: BLE001 - whatever went wrong, tell the user instead of vanishing
        traceback.print_exc()
        pipe.send(
            {
                "state": "stopped",
                "message": f"The simulation stopped. {error}",
                "paused": True,
                "time": 0.0,
                "brain": None,
                "problem": None,
            }
        )


class PlaySession:
    """The app's handle on the simulation process. Always holds only the newest frame."""

    def __init__(self, robot: str):
        self.robot = robot
        self.frame: bytes | None = None
        self.status: dict = dict(_STARTING)
        self.process: mp.process.BaseProcess | None = None
        self._pipe: Connection | None = None
        self._stopping = False
        self._listeners: set[Callable[[], None]] = set()

    def start(self) -> None:
        context = mp.get_context("spawn")
        self._pipe, child = context.Pipe()
        self.process = context.Process(target=_run, args=(self.robot, child), daemon=True)
        self.process.start()
        child.close()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        try:
            while True:
                message = self._pipe.recv()
                if isinstance(message, bytes):
                    self.frame = message
                else:
                    self.status = message
                self._notify()
        except (EOFError, OSError):
            if not self._stopping and self.status["state"] != "stopped":
                self.status = {
                    **self.status,
                    "state": "stopped",
                    "message": "The simulation stopped unexpectedly. Restart the app to continue.",
                }
                self._notify()

    def subscribe(self, listener: Callable[[], None]) -> Callable[[], None]:
        """Call `listener` (from another thread) whenever there is news. Returns a function to stop."""
        self._listeners.add(listener)
        return lambda: self._listeners.discard(listener)

    def _notify(self) -> None:
        for listener in tuple(self._listeners):
            try:
                listener()
            except RuntimeError:  # its event loop has just closed
                self._listeners.discard(listener)

    def command(self, name: str) -> None:
        if name not in COMMANDS:
            raise ValueError(f"Unknown command {name!r}. Use one of: {', '.join(COMMANDS)}")
        self._send(name)

    def steer(self, forward: float, sideways: float, turn: float) -> None:
        asked = (float(forward), float(sideways), float(turn))
        if not all(map(math.isfinite, asked)):
            raise ValueError("Steering needs ordinary numbers.")
        self._send(
            "steer",
            tuple(max(-m, min(m, v)) for v, m in zip(asked, STEER_LIMITS, strict=True)),
        )

    def use_brain(self, id: str, label: str, path: str | None) -> None:
        """Swap the brain and start again. No path means the built-in standing rule."""
        self._send("brain", {"id": id, "label": label, "learned": path is not None, "path": path})

    def _send(self, command: str, value=None) -> None:
        try:
            self._pipe.send((command, value))
        except OSError:
            pass  # already stopped, and the status says so

    def stop(self) -> None:
        self._stopping = True
        if self._pipe:
            self._pipe.close()
        if self.process:
            self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
