"""Run a simulation in its own process, at real-time speed, so the app can never freeze it (or the reverse)."""

import multiprocessing as mp
import threading
import time
import traceback
from collections.abc import Callable
from multiprocessing.connection import Connection

COMMANDS = ("pause", "resume", "restart")
STATUS_EVERY = 5  # frames between status messages: 10 per second
_STARTING = {
    "state": "starting",
    "message": "Starting the simulation",
    "paused": False,
    "time": 0.0,
}


def _describe(sim, paused: bool, speed: float) -> dict:
    s = sim.status()
    if s.fallen:
        state, message = "fallen", f"{sim.robot.name} has fallen over"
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
    }


def _run(robot: str, pipe: Connection) -> None:
    from .brains import StandBrain  # imported here: only the child needs the engine
    from .robots import load_robot
    from .simulation import Simulation
    from .view import pack_frame

    try:
        sim = Simulation(robot, StandBrain(len(load_robot(robot).motors)))
        paused, seq, speed = False, 0, 1.0
        due = mark = time.perf_counter()
        mark_time = sim.data.time

        def send(with_status: bool) -> None:
            pipe.send(pack_frame(seq, sim))
            if with_status:
                pipe.send(_describe(sim, paused, speed))

        send(True)
        while True:
            changed = False
            while pipe.poll(0.05 if paused else 0):
                command, changed = pipe.recv(), True
                if command == "restart":
                    sim.reset()
                else:
                    paused = command == "pause"
                due = mark = time.perf_counter()
                mark_time = sim.data.time
            if not paused:
                sim.step()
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
        try:
            self._pipe.send(name)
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
