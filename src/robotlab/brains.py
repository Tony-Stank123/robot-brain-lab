"""The one interface every robot brain shares: reset() and act(observation) -> action.

Everything is batched. `N` is the number of robots: 1 when playing, thousands when training.
"""

from typing import Protocol, runtime_checkable

import torch
from torch import Tensor

Observation = dict[str, Tensor]  # each sense by name, shaped [N, size]


class BrainError(Exception):
    """A brain gave an unusable action. The message is safe to show to a beginner."""


@runtime_checkable
class Brain(Protocol):
    def reset(self, env_ids: Tensor | None = None) -> None:
        """Forget everything, for all robots or only those listed."""

    def act(self, obs: Observation) -> Tensor:
        """Return [N, motors]. Zero means "hold the standing pose"."""


class StandBrain:
    """Hold the standing pose, and push back when gravity makes the soft motors sag.

    It remembers how far each joint has sagged over time and corrects a little more on every
    decision. Engineers call this integral control. No learning is involved.
    """

    rate = 0.02  # correction added per decision, per radian of sag. 0.05 makes the dog sway
    max_correction = 2.0

    def __init__(self, motors: int):
        self.motors = motors
        self._correction: Tensor | None = None

    def reset(self, env_ids: Tensor | None = None) -> None:
        if env_ids is None:
            self._correction = None
        elif self._correction is not None:
            self._correction[env_ids] = 0

    def act(self, obs: Observation) -> Tensor:
        sag = obs["joint_positions"]
        if self._correction is None:
            self._correction = torch.zeros_like(sag)
        self._correction = (self._correction - self.rate * sag).clamp(
            -self.max_correction, self.max_correction
        )
        return self._correction


class RestBrain:
    """Always rest: every motor keeps its resting command."""

    def __init__(self, motors: int):
        self.motors = motors

    def reset(self, env_ids: Tensor | None = None) -> None:
        pass

    def act(self, obs: Observation) -> Tensor:
        some = obs["gravity"]
        return torch.zeros(some.shape[0], self.motors, device=some.device)


def checked_act(brain: Brain, obs: Observation, motors: int) -> Tensor:
    """Ask a brain for an action and refuse it if it could break the simulation."""
    n = next(iter(obs.values())).shape[0]
    action = brain.act(obs)
    if tuple(action.shape) != (n, motors):
        raise BrainError(
            f"The brain must give {motors} numbers for each of {n} robot(s), "
            f"shape ({n}, {motors}), but got shape {tuple(action.shape)}."
        )
    bad = ~torch.isfinite(action)
    if bad.any():
        robot, motor = bad.nonzero()[0].tolist()
        raise BrainError(
            f"The brain gave {action[robot, motor].item()} for motor {motor} (robot {robot}). "
            "Every value must be an ordinary number."
        )
    return action
