"""Run a simulation in its own process, at real-time speed, so the app can never freeze it (or the reverse)."""

import contextlib
import math
import multiprocessing as mp
import threading
import time
import traceback
from collections.abc import Callable
from multiprocessing.connection import Connection

from .robots import load_robot

COMMANDS = ("pause", "resume", "restart", "heal")
GET_UP_AFTER = 2.0  # seconds on the ground before starting again
SHOW_THE_END = 1.6  # seconds it waits at the flag, before the next try
LYING = 0.45  # a machine with legs is on its belly below this share of its standing height
LYING_FOR = 1.0  # seconds it may take to get up again before that counts as a fall
STATUS_EVERY = 5  # frames between status messages: 10 per second
SILENCE = 12.0  # seconds without news before we decide the simulation hangs
_STARTING = {
    "state": "starting",
    "message": "Starting the simulation",
    "paused": False,
    "time": 0.0,
    "brain": None,
    "problem": None,
}
_MOVING = {"legs": "walking", "wheels": "driving", "rotors": "flying"}


class Player:
    """One machine being watched, with everything needed to describe it."""

    def __init__(self, sim, brain: dict):
        self.sim, self.brain = sim, brain
        self.speed = self.turning = self.down_for = self.low_for = 0.0
        self.samples: list[list[float]] = []  # every step since the last status, for the charts
        self.tries = self.reached = 0
        self.last = self.best = None  # seconds
        self.wait, self.ended = 0.0, ""  # after the end of a try, it stands still for a moment
        self.allowed = None
        if sim.world.flag and sim.seeks:
            from .flag import course_for

            self.allowed = course_for(sim.world, sim.robot.id).seconds

    def step(self) -> None:
        sim = self.sim
        if self.wait > 0:
            self.wait -= sim.decision_seconds
            if self.wait <= 0:
                self.restart()
            return
        sim.step()
        s = sim.status()
        self.speed += (sim.body_velocity()[0] - self.speed) * 0.04
        self.turning += (sim.data.qvel[5] - self.turning) * 0.04
        feet = sum(1 << i for i, down in enumerate(s.feet_down) if down)
        now = s.time, self.speed, self.turning, s.height
        self.samples.append([*(round(float(v), 3) for v in now), feet])
        low = sim.robot.kind == "legs" and s.height < LYING * sim.robot.standing_height
        self.low_for = self.low_for + sim.decision_seconds if low else 0.0
        self.down_for = self.down_for + sim.decision_seconds if self.down(s) else 0.0
        if self.down_for > GET_UP_AFTER:
            self.tries += 1
            self.restart()
        elif sim.world.flag:
            self._watch_the_flag()

    def _watch_the_flag(self) -> None:
        from .evaluate import flag_ended

        end, now = flag_ended(self.sim, self.allowed or math.inf), float(self.sim.data.time)
        if end not in ("reached", "slow"):
            return  # after a fall, it lies there for a moment first
        self.tries += 1
        self.ended, self.wait = end, SHOW_THE_END
        if end == "reached":
            self.reached += 1
            self.last, self.best = now, min(now, self.best or math.inf)

    def down(self, status) -> bool:
        return status.fallen or self.low_for > LYING_FOR

    def restart(self) -> None:
        self.sim.reset()
        self.speed = self.turning = self.down_for = self.low_for = self.wait = 0.0
        self.ended = ""

    def _flag(self) -> dict | None:
        if not self.sim.world.flag:
            return None
        return {
            "distance": round(math.hypot(*self.sim.to_flag()), 2),
            "seeks": self.sim.seeks,  # it finds its own way, so you don't steer it
            "allowed": self.allowed,  # seconds
        } | {name: getattr(self, name) for name in ("tries", "reached", "last", "best")}

    def describe(self) -> dict:
        sim, s, name = self.sim, self.sim.status(), self.sim.robot.name
        forward, sideways, turn = sim.command
        can_steer, kind = self.brain["steers"], sim.robot.kind
        # With many legs, one of them may hang in the air while it stands perfectly well
        steady = 2 * sum(s.feet_down) > len(s.feet_down) or all(s.feet_down)
        if self.ended == "reached":
            state, message = "arrived", f"{name} reached the flag in {self.last:.1f} s"
        elif self.ended == "slow":
            state, message = "late", f"{name} ran out of time"
        elif self.down(s):
            state = "fallen"
            message = f"{name} has crashed" if sim.robot.flies else f"{name} has fallen over"
        elif sim.seeks and sim.world.flag:
            state, message = "walking", f"{name} is looking for the flag"
        elif (forward or sideways) and can_steer and abs(self.speed) > 0.1:
            state, message = "walking", f"{name} is {_MOVING[kind]}"
        elif turn and can_steer and (kind != "legs" or not all(s.feet_down)):
            state, message = "walking", f"{name} is turning"
        elif sim.robot.flies:
            state, message = "standing", f"{name} is hovering"
        elif steady and s.tilt_degrees < 5:
            state, message = "standing", f"{name} is standing"
        else:
            state, message = "moving", f"{name} is finding its balance"
        samples, self.samples = self.samples, []
        return {
            "state": state,
            "message": message,
            "robot": sim.robot.id,
            "height": s.height,
            "tilt_degrees": s.tilt_degrees,
            "feet_down": list(s.feet_down),
            "walking_speed": self.speed,  # forward m/s, averaged over about half a second
            "turning": self.turning,  # rad/s, averaged the same way
            "samples": samples,  # time, speed, turning, height, and one bit for each foot that is down
            "brain": self.brain,
            "flag": self._flag(),
        }


def _run(stage: dict, pipe: Connection) -> None:
    import torch

    from .library import open_brain  # imported here: only the child needs the engine
    from .simulation import Simulation
    from .view import pack_frame
    from .worlds import World

    torch.set_num_threads(1)  # one small brain runs faster without sharing the work

    def player(brain: dict) -> Player:
        brain = dict(brain)
        path = brain.pop("path")
        sim = Simulation(stage["robot"], open_brain(path, stage["robot"]), world)
        return Player(sim, brain)

    try:
        world = World.from_dict(stage["world"])
        players = [player(stage["brain"])]
        command, weak, grip, load, slope = (0.0, 0.0, 0.0), {}, world.grip, 0.0, 0.0
        paused, seq, speed, problem = False, 0, 1.0, stage.get("problem")
        due = mark = last_sent = time.perf_counter()
        done = 0.0  # simulated seconds since `mark`. The clock itself goes back after a fall

        def send(with_status: bool) -> None:
            nonlocal last_sent
            last_sent = time.perf_counter()
            pipe.send(pack_frame(seq, stage["version"], [p.sim for p in players]))
            if with_status:
                first, *others = [p.describe() for p in players]
                pipe.send(
                    first
                    | {
                        "paused": paused,
                        "time": players[0].sim.data.time,
                        "speed": speed,  # 1.0 means real time
                        "asked": list(players[0].sim.asked),
                        "problem": problem,
                        "weak": weak,
                        "grip": grip,
                        "load": load,
                        "slope": slope,
                        "target_height": players[0].sim.target_height,
                        "rival": others[0] if others else None,
                        "scene": stage["version"],
                    }
                )

        send(True)
        while True:
            changed = False
            while pipe.poll(0.05 if paused else 0):
                (name, value), changed = pipe.recv(), True
                sims = [p.sim for p in players]
                if name == "stage":
                    try:
                        stage, old = value, (stage, world, players)
                        world = World.from_dict(stage["world"])
                        brains = [stage["brain"], *([stage["rival"]] if stage["rival"] else [])]
                        players = [player(b) for b in brains]
                        weak, grip, load, slope, problem = {}, world.grip, 0.0, 0.0, None
                    except (OSError, ValueError, SyntaxError) as error:
                        stage, world, players = old[0] | {"version": value["version"]}, *old[1:]
                        problem = f"Could not use '{value['brain']['label']}': {error}"
                        pipe.send(("refused", value["version"]))
                    height = value.get("target_height")
                    for p in players:
                        p.sim.command = command
                        p.sim.target_height = height or p.sim.robot.standing_height
                elif name == "restart":
                    for p in players:
                        p.restart()
                elif name == "steer":
                    command = value
                    for sim in sims:
                        sim.command = value
                    continue  # nothing about the timing has changed
                elif name == "height":
                    for sim in sims:
                        sim.target_height = value
                    continue
                elif name == "shove":
                    for sim in sims:
                        sim.shove(*value)
                    continue
                elif name == "grip":
                    grip = value
                    for sim in sims:
                        sim.set_grip(value)
                elif name == "load":
                    load = value
                    for sim in sims:
                        sim.set_load(value)
                elif name == "slope":
                    slope = value
                    for sim in sims:
                        sim.set_slope(value)
                elif name == "limb":
                    limb, strength = value
                    if limb in sims[0].robot.limbs:
                        weak = {k: v for k, v in (weak | {limb: strength}).items() if v < 1}
                        for sim in sims:
                            sim.set_strength(limb, strength)
                elif name == "heal":
                    weak, grip, load, slope = {}, world.grip, 0.0, 0.0
                    for sim in sims:
                        sim.heal()
                        sim.set_grip(world.grip)
                else:
                    paused = name == "pause"
                due = mark = time.perf_counter()
                done = 0.0
            if not paused:
                for p in players:
                    p.step()
                done += players[0].sim.decision_seconds
            lead = players[0].sim
            if changed or not paused:
                seq += 1
                now = time.perf_counter()
                if now - mark >= 1:
                    speed = done / (now - mark)
                    mark, done = now, 0.0
                send(changed or seq % STATUS_EVERY == 0)
            elif time.perf_counter() - last_sent > 1:
                send(True)  # show that we are still alive
            if not paused:
                due += lead.decision_seconds
                wait = due - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                elif wait < -0.25:  # too slow to catch up: run slower than real time instead
                    due = time.perf_counter()
    except (BrokenPipeError, EOFError, KeyboardInterrupt):
        pass  # the app closed
    except Exception as error:  # noqa: BLE001 - whatever went wrong, tell the user instead of vanishing
        traceback.print_exc()
        with contextlib.suppress(OSError):
            pipe.send(
                {**_STARTING, "state": "stopped", "message": f"The simulation stopped. {error}"}
            )


class PlaySession:
    """The app's handle on the simulation process. Always holds only the newest frame.

    Brains can contain code written by the user, which only ever runs in that process. If it crashes
    or hangs, the process is replaced and the machine goes back to its resting brain.
    """

    def __init__(self, robot: str):
        self.stage = {
            "robot": robot,
            "world": {},
            "brain": dict(REST),
            "rival": None,
            "version": 1,
        }
        self.frame: bytes | None = None
        self.status: dict = dict(_STARTING)
        self.process: mp.process.BaseProcess | None = None
        self._pipe: Connection | None = None
        self._stopping = False
        self._listeners: set[Callable[[], None]] = set()
        self._news = time.monotonic()
        self._lock = threading.RLock()
        self._works = dict(self.stage)  # the last setup that was seen running

    def start(self) -> None:
        if self.process:
            return
        self._launch()
        threading.Thread(target=self._watch, daemon=True).start()

    def _launch(self) -> None:
        context = mp.get_context("spawn")
        self._news = time.monotonic() + 20  # opening everything the first time is slow
        self._pipe, child = context.Pipe()
        self.process = context.Process(target=_run, args=(self.stage, child), daemon=True)
        self.process.start()
        child.close()
        threading.Thread(target=self._read, args=(self._pipe,), daemon=True).start()

    def _read(self, pipe: Connection) -> None:
        try:
            while True:
                message = pipe.recv()
                if pipe is not self._pipe:
                    return
                self._news = time.monotonic()
                if isinstance(message, bytes):
                    self.frame = message
                elif isinstance(message, tuple):
                    with self._lock:
                        if message[1] == self.stage["version"]:
                            self.stage = self._works | {"version": message[1]}
                    continue
                else:
                    self.status = message
                    if message.get("scene") == self.stage["version"]:
                        self._works = dict(self.stage)
                self._notify()
        except (EOFError, OSError):
            pass

    def _watch(self) -> None:
        """Replace the simulation if it died or hangs."""
        while not self._stopping:
            time.sleep(0.25)
            with self._lock:
                if self._stopping:
                    return
                dead = not self.process.is_alive()
                if not dead and time.monotonic() - self._news < SILENCE:
                    continue
                self._replace(dead)

    def _replace(self, dead: bool) -> None:
        label, resting = self.stage["brain"]["label"], self.stage["brain"]["path"] is None
        reason = self.status["message"] if self.status["state"] == "stopped" else ""
        if resting and self.status["state"] == "stopped" and self.stage["world"] == {}:
            return  # even the simplest setup fails, so trying again won't help
        what = "stopped with an error" if dead else "took too long to answer"
        self.stage |= {"brain": dict(REST), "rival": None, "version": self.stage["version"] + 1}
        self.stage["problem"] = f"'{label}' {what}, so it was switched off. {reason}".strip()
        if resting:
            self.stage["world"] = {}
        self._kill()
        self.status = dict(_STARTING)
        self._notify()
        self._launch()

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
        limits = load_robot(self.stage["robot"]).steer_limits
        asked = _numbers(forward, sideways, turn)
        self._send("steer", tuple(max(-m, min(m, v)) for v, m in zip(asked, limits, strict=True)))

    def height(self, metres: float) -> None:
        self._send("height", max(0.3, min(3.0, *_numbers(metres))))

    def shove(self, sideways: float, forward: float) -> None:
        self._send("shove", tuple(max(-4.0, min(4.0, v)) for v in _numbers(sideways, forward)))

    def grip(self, grip: float) -> None:
        self._send("grip", max(0.02, min(2.0, *_numbers(grip))))

    def load(self, kilograms: float) -> None:
        self._send("load", max(0.0, min(20.0, *_numbers(kilograms))))

    def slope(self, degrees: float) -> None:
        self._send("slope", max(-30.0, min(30.0, *_numbers(degrees))))

    def limb(self, name: str, strength: float) -> None:
        self._send("limb", (str(name), max(0.0, min(1.0, *_numbers(strength)))))

    def set_stage(self, **changes) -> int:
        """Change the machine, world, brain or rival. Returns the version of the new scene."""
        with self._lock:
            self.stage.pop("problem", None)
            self.stage |= changes | {"version": self.stage["version"] + 1}
            self._send("stage", dict(self.stage))
            return self.stage["version"]

    def use_brain(self, id: str, label: str, path: str | None, **more) -> None:
        """Swap the brain and start again. No path means the machine's resting brain."""
        self.set_stage(brain=brain_choice(id, label, path, **more))

    def _send(self, command: str, value=None) -> None:
        with contextlib.suppress(OSError):  # already stopped, and the status says so
            self._pipe.send((command, value))

    def _kill(self) -> None:
        self._pipe.close()
        self.process.join(timeout=2 if self._stopping else 0.2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)

    def stop(self) -> None:
        self._stopping = True
        with self._lock:
            if self.process:
                self._kill()


def _numbers(*values) -> tuple[float, ...]:
    found = tuple(float(v) for v in values)
    if not all(map(math.isfinite, found)):
        raise ValueError("These must be ordinary numbers.")
    return found


def brain_choice(id: str, label: str, path: str | None, steers: bool | None = None) -> dict:
    steers = path is not None if steers is None else steers
    learned = path is not None and str(path).endswith(".pt")
    return {"id": id, "label": label, "path": path, "learned": learned, "steers": steers}


REST = brain_choice("stand", "Resting rule", None)
