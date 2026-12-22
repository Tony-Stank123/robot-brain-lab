"""What the rest of the app needs to know about a robot."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import mujoco
import numpy as np

PREFIX = "robot/"


@dataclass(frozen=True)
class Robot:
    id: str
    name: str
    version: int
    licence: str
    citation: str
    folder: Path
    motors: tuple[str, ...]  # the documented action order
    feet: tuple[str, ...]
    trunk: str
    standing_pose: np.ndarray = field(repr=False)  # radians, in action order
    action_scale: np.ndarray = field(repr=False)  # radians per 1.0 of action
    substeps: int  # physics steps per brain decision
    standing_height: float  # metres, centre of the body at the start
    build_model: Callable[[], mujoco.MjModel] = field(repr=False)
    pretrained: str = ""  # what the pre-trained brain in brains/walker.pt went through

    @property
    def pretrained_path(self) -> Path:
        return self.folder / "brains" / "walker.pt"

    @cached_property
    def _actuator_order(self) -> np.ndarray:
        model = self.build_model()
        joints = [model.joint(j).name.removeprefix(PREFIX) for j in model.actuator_trnid[:, 0]]
        return np.array([self.motors.index(j) for j in joints])

    def action_to_targets(self, action: np.ndarray) -> np.ndarray:
        """Turn 12 action numbers into target joint angles.

        Not clipped to the joint limits, because training does not clip either. The motors'
        torque limits are part of the physics model.
        """
        return self.standing_pose + self.action_scale * action

    def targets_to_ctrl(self, targets: np.ndarray) -> np.ndarray:
        """Reorder from our action order to MuJoCo's actuator order, which differs."""
        return targets[self._actuator_order]
