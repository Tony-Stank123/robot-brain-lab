"""Learning by trial and error on any computer, without a graphics card.

It changes the numbers in a block brain at random, tries the result in the simulator, and keeps what
scores better. Engineers call this a (1+1) evolution strategy. It can't invent new blocks.
"""

import copy
import multiprocessing as mp
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from .blocks import BLOCKS
from .designs import design_brain
from .evaluate import start_for, suite_for
from .simulation import Simulation

SECONDS = 5.0
ORDERS = ((0.5, 0.0, 0.0), (0.3, 0.0, 0.4))  # go straight on, and go round a bend


def numbers_of(blocks: dict[str, Any]) -> list[tuple[int, str, float, float]]:
    """Every number in a drawing that may be changed: which block, its name, lowest and highest."""
    found = []
    for i, node in enumerate(blocks["nodes"]):
        block = BLOCKS.get(node.get("kind"))
        for s in block.settings if block else ():
            if not s.choices:
                found.append((i, s.name, s.low, s.high))
    return found


def score(design: dict[str, Any]) -> float:
    """100 is doing exactly what it is told, twice. Falling, or going another way, costs points."""
    sim = Simulation(design["robot"], design_brain(design))
    suite, steps, total = suite_for(design["robot"]), round(SECONDS / 0.02), 0.0
    for trial, order in enumerate(ORDERS):
        sim.reset(start_for(suite, trial, len(sim.robot.joints)))
        sim.command = order
        speeds, turns = [], []
        for _ in range(steps):
            sim.step()
            if sim.status().fallen:
                break
            speeds.append(float(sim.body_velocity()[0]))
            turns.append(float(sim.data.qvel[5]))
        first = steps // 5  # it may take a second to get going
        if len(speeds) <= first:
            continue
        wrong = abs(np.mean(speeds[first:]) - order[0]) / 0.5
        wrong += abs(np.mean(turns[first:]) - order[2]) / 0.8
        # Below 0 is allowed, or everything that is far off would look equally bad
        total += (len(speeds) / steps) * (1 - wrong)
    return round(float(100 * total / len(ORDERS)), 1)


def tune(
    design: dict[str, Any], tries: int, seed: int, tell: Callable[[dict[str, Any]], None]
) -> None:
    """Report every try as it happens: {"score", "kept"}, and the whole drawing when it was kept."""
    rng, numbers = np.random.default_rng(seed), numbers_of(design["blocks"])
    if not numbers:
        raise ValueError("There are no numbers to change. Add a node such as Trot or Multiply.")
    best, size = copy.deepcopy(design), 0.3
    top = score(best)
    tell({"score": top, "kept": True, "blocks": best["blocks"]})
    for _ in range(tries):
        new = copy.deepcopy(best)
        for i, name, low, high in numbers:
            settings = new["blocks"]["nodes"][i].setdefault("settings", {})
            now = float(settings.get(name, _default(new["blocks"]["nodes"][i]["kind"], name)))
            step = size * rng.normal() * max(abs(now), 0.3)
            settings[name] = round(float(np.clip(now + step, low, high)), 3)
        try:
            points = score(new)
        except ValueError:
            points = -100.0  # such as a Limit block whose lowest is above its highest
        kept = bool(points > top)
        if kept:
            best, top = new, points
        # Search further away after a success, and closer by after failures
        size = min(size * 1.3, 0.6) if kept else max(size * 0.93, 0.05)
        tell({"score": points, "kept": kept} | ({"blocks": new["blocks"]} if kept else {}))


def _default(kind: str, name: str) -> float:
    return next(s.default for s in BLOCKS[kind].settings if s.name == name)


def _work(design: dict[str, Any], tries: int, seed: int, pipe) -> None:
    import torch

    torch.set_num_threads(1)
    try:
        tune(design, tries, seed, lambda news: pipe.send(("try", news)))
        pipe.send(("done", None))
    except Exception as e:  # noqa: BLE001 - it may contain your own code
        pipe.send(("failed", str(e) or type(e).__name__))


class TuningDesk:
    """Runs one search at a time, in a program of its own."""

    LIMIT = 60.0  # seconds without any news

    def __init__(self):
        self._lock = threading.Lock()
        self._process: mp.process.BaseProcess | None = None
        self._state: dict[str, Any] = {"state": "idle", "tries": [], "wanted": 0}

    def start(self, design: dict[str, Any], tries: int = 40, seed: int = 0) -> None:
        with self._lock:
            if self._state["state"] == "running":
                raise RuntimeError("It is already practising.")
            context = mp.get_context("spawn")
            pipe, child = context.Pipe(duplex=False)
            self._process = context.Process(
                target=_work, args=(design, tries, seed, child), daemon=True
            )
            self._process.start()
            child.close()
            self._state = {"state": "running", "name": design["name"], "robot": design["robot"], "tries": [],
                           "wanted": tries, "blocks": None, "problem": ""}  # fmt: skip
            threading.Thread(
                target=self._listen, args=(pipe, self._process, self._state), daemon=True
            ).start()

    def _listen(self, pipe, process, state: dict[str, Any]) -> None:
        end, problem = "failed", "The search stopped unexpectedly."
        try:
            while pipe.poll(self.LIMIT):
                kind, news = pipe.recv()
                if kind == "try":
                    with self._lock:
                        state["blocks"] = news.pop("blocks", None) or state["blocks"]
                        state["tries"] = [*state["tries"], news]
                    continue
                end, problem = kind, news or ""
                break
            else:
                problem = "The brain took too long to answer."
        except (EOFError, OSError):
            pass
        process.terminate()
        process.join()
        with self._lock:
            if state["state"] == "running":
                state.update(state=end, problem=problem)

    def state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def stop(self) -> None:
        """Stop looking. What was found so far is kept."""
        with self._lock:
            if self._state["state"] == "running":
                self._state["state"] = "done"
                self._process.terminate()

    close = stop
