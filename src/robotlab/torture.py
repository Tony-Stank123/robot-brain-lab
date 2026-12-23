"""The torture test: shoves, ice, broken limbs and obstacles, always the same ones in the same order.

Never edit a published suite. Add torture@2, so old scores stay comparable.
"""

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .brains import Brain
from .robots import load_robot
from .simulation import Simulation, Start
from .worlds import EMPTY, PRESETS, World

SUITE = "torture@1"
COMMAND = (0.5, 0.0, 0.0)
WARM_UP, AFTER, END = 2.0, 6.0, 2.0  # seconds: before the trouble, after it, and how much is judged
CLOSE = 0.25  # m/s from the asked speed that still counts as keeping going
TRIALS = 3
NOT_FOR_FLAGS = (
    "This test asks a brain to follow your steering, and this one goes to a flag. "
    "Its own test is on its page in the Train screen."
)
SHOVES, GRIPS = (1.0, 1.5, 2.0), (0.3, 0.1, 0.05)


@dataclass(frozen=True)
class Challenge:
    group: str
    label: str
    start: Callable[[Simulation, int], None]  # causes the trouble
    world: World = EMPTY
    seconds: float = AFTER


@dataclass(frozen=True)
class Result:
    group: str
    label: str
    trials: int
    survived: int  # did not fall
    kept_going: int  # did not fall, and still followed the command at the end
    recovery: (
        float | None
    )  # seconds until it followed the command again, averaged over those that did


def challenges(robot: str) -> list[Challenge]:
    machine = load_robot(robot)
    found = [
        Challenge("Shoves", f"{speed} m/s", lambda sim, t, v=speed: sim.shove(v * (-1) ** t))
        for speed in SHOVES
    ]
    if not machine.flies:
        found += [
            Challenge(
                "Slippery floor", f"grip {g} and a shove", lambda sim, t, g=g: _ice(sim, t, g)
            )
            for g in GRIPS
        ]
    found += [
        Challenge("Broken parts", f"limp {limb}", lambda sim, _, b=limb: sim.set_strength(b, 0))
        for limb in machine.limbs
    ]
    course = "gates" if machine.flies else "obstacles"
    found.append(
        Challenge("Obstacles", PRESETS[course].name, lambda *_: None, PRESETS[course], 14.0)
    )
    return found


def _ice(sim: Simulation, trial: int, grip: float) -> None:
    sim.set_grip(grip)
    sim.shove(1.0 * (-1) ** trial)


def _try(sim: Simulation, challenge: Challenge, trial: int) -> tuple[bool, bool, float | None]:
    rng = np.random.default_rng([1, trial])
    sim.heal()
    sim.set_grip(1)
    sim.reset(Start(joint_offsets=rng.uniform(-0.05, 0.05, len(sim.robot.joints)), lift=0.01))
    sim.command = COMMAND
    dt, speeds = sim.decision_seconds, []
    for i in range(round((WARM_UP + challenge.seconds) / dt)):
        if i == round(WARM_UP / dt):
            challenge.start(sim, trial)
        sim.step()
        speeds.append(sim.body_velocity()[:2])
        if sim.status().fallen or (sim.ground_contact().trunk and not challenge.world.objects):
            return False, False, None
    after = np.array(speeds[round(WARM_UP / dt) :])
    off = np.linalg.norm(after - COMMAND[:2], axis=1)
    window = round(0.5 / dt)  # follows again: close for half a second on average
    smooth = np.convolve(off, np.ones(window) / window, "valid")
    close = np.flatnonzero(smooth < CLOSE)
    kept = np.linalg.norm(after[-round(END / dt) :].mean(0) - COMMAND[:2]) < CLOSE
    return True, bool(kept), float(close[0] * dt) if kept and len(close) else None


def torture(
    brain: Brain, robot: str, progress: Callable[[int, int], None] | None = None
) -> dict[str, Any]:
    if getattr(brain, "seeks_flag", False):
        raise ValueError(NOT_FOR_FLAGS)
    todo, results = challenges(robot), []
    sims: dict[int, Simulation] = {}
    for i, challenge in enumerate(todo):
        key = id(challenge.world)
        sim = sims.get(key) or sims.setdefault(key, Simulation(robot, brain, challenge.world))
        tries = [_try(sim, challenge, t) for t in range(TRIALS)]
        back = [t[2] for t in tries if t[2] is not None]
        results.append(
            Result(
                challenge.group,
                challenge.label,
                TRIALS,
                sum(t[0] for t in tries),
                sum(t[1] for t in tries),
                float(np.mean(back)) if back and challenge.group == "Shoves" else None,
            )
        )
        if progress:
            progress(i + 1, len(todo))
    return report(robot, results)


def report(robot: str, results: list[Result]) -> dict[str, Any]:
    groups = {}
    for r in results:
        groups.setdefault(r.group, []).append(r)
    scores = {
        name: 100 * sum(r.kept_going for r in rs) / sum(r.trials for r in rs)
        for name, rs in groups.items()
    }
    return {
        "suite": SUITE,
        "robot": robot,
        "score": math.floor(np.mean(list(scores.values())) + 0.5),  # every group counts the same
        "groups": [
            {"name": name, "score": round(scores[name]), "results": [asdict(r) for r in rs]}
            for name, rs in groups.items()
        ],
    }
