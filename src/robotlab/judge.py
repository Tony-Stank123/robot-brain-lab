"""Ask what a reward would teach, before spending an hour on training.

It shows the reward a few behaviours and adds up the points of each. If standing still earns more than
doing the job, a machine will learn to stand still. Engineers call that reward hacking.
"""

from typing import Any

import numpy as np
import torch

from .brains import Observation
from .library import open_brain, rest_brain
from .programs import SURROUNDINGS, Moment, Reward
from .robots import load_robot
from .simulation import Simulation

SECONDS = 6.0
ASKED = 0.5  # m/s


class Fidgets:
    """Shakes its motors and goes nowhere in particular."""

    def __init__(self, motors: int):
        self.motors = motors
        self.reset()

    def reset(self, env_ids=None) -> None:
        self._rng = np.random.default_rng(0)

    def act(self, obs: Observation) -> torch.Tensor:
        return torch.tensor(self._rng.normal(0, 0.7, (1, self.motors)), dtype=torch.float32)


def _points(reward: Reward, sim: Simulation, steer: float) -> tuple[float, float, bool]:
    """Average points a second, average speed, and whether it fell."""
    sim.reset()
    sim.command = (steer, 0.0, 0.0)
    asked = torch.tensor([[ASKED, 0.0, 0.0]])
    earned, speeds, steps = 0.0, [], round(SECONDS / sim.decision_seconds)
    for _ in range(steps):
        sim.step()
        around = sim.surroundings()
        moment = Moment(
            **{f: getattr(around, f) for f in SURROUNDINGS},
            command=asked,
            action=torch.tensor(sim._last_action, dtype=torch.float32)[None],
        )
        earned += float(reward.give(moment)[0]) * reward.weight
        speeds.append(float(sim.body_velocity()[0]))
        if sim.status().fallen:
            break  # as in training, the try is over, and nothing more is earned
    return earned / SECONDS, float(np.mean(speeds)), sim.status().fallen


def judge(name: str, text: str, robot: str) -> dict[str, Any]:
    machine, reward = load_robot(robot), Reward(name, text)
    if not machine.pretrained_path.exists():
        raise ValueError("This machine has no pre-trained brain to compare with.")
    motors, walker = len(machine.motors), open_brain(machine.pretrained_path, robot)
    behaviours = (
        ("Does what you ask", walker, ASKED),
        ("Stays where it is", rest_brain(robot), 0.0),
        ("Goes too fast", walker, 1.0),
        ("Goes backwards", walker, -ASKED),
        ("Shakes its motors", Fidgets(motors), 0.0),
    )
    rows = []
    for label, brain, steer in behaviours:
        points, speed, fell = _points(reward, Simulation(robot, brain), steer)
        rows.append({"label": label, "points": round(points, 3), "speed": round(speed, 2), "fell": fell})  # fmt: skip
    job, others = rows[0]["points"], rows[1:]
    best = max(others, key=lambda r: r["points"])
    margin = max(0.05 * max(abs(job), abs(best["points"])), 1e-6)
    return {"rows": rows, "good": job > best["points"] + margin, "best_other": best["label"]}
