"""One robot, one brain, on the CPU. Used for playing and testing."""

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from .brains import Brain, Observation, checked_act
from .robots import load_robot
from .robots.base import PREFIX

FALLEN_DEGREES = 70.0  # the same limit training uses


@dataclass(frozen=True)
class Status:
    time: float
    height: float  # metres, centre of the body
    tilt_degrees: float
    feet_down: tuple[bool, ...]  # in the robot's documented foot order
    fallen: bool


class Simulation:
    def __init__(self, robot: str, brain: Brain):
        self.robot = load_robot(robot)
        self.brain = brain
        self.model = self.robot.build_model()
        self.data = mujoco.MjData(self.model)
        self.motors = len(self.robot.motors)
        joints = [self.model.joint(PREFIX + m) for m in self.robot.motors]
        self._qpos = np.array([j.qposadr[0] for j in joints])
        self._qvel = np.array([j.dofadr[0] for j in joints])
        self._trunk = self.model.body(PREFIX + self.robot.trunk).id
        self._ground = self.model.geom("terrain").id
        self._feet = [self.model.geom(f"{PREFIX}{f}_foot_collision").id for f in self.robot.feet]
        self.reset()

    @property
    def decision_seconds(self) -> float:
        return self.model.opt.timestep * self.robot.substeps

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = 0, 0, self.robot.standing_height
        self.data.qpos[self._qpos] = self.robot.standing_pose
        self._last_action = np.zeros(self.motors)
        self.brain.reset()
        self.refresh()

    def refresh(self) -> None:
        """Bring sensors and contacts up to date with the current position."""
        mujoco.mj_forward(self.model, self.data)

    def observe(self) -> Observation:
        d = self.data
        senses = {
            "body_velocity": d.sensor(PREFIX + "imu_lin_vel").data,
            "body_rotation": d.sensor(PREFIX + "imu_ang_vel").data,
            "gravity": -d.xmat[self._trunk].reshape(3, 3)[2],  # "down", as the body feels it
            "joint_positions": d.qpos[self._qpos] - self.robot.standing_pose,
            "joint_speeds": d.qvel[self._qvel],
            "last_action": self._last_action,
        }
        return {k: torch.tensor(v, dtype=torch.float32).unsqueeze(0) for k, v in senses.items()}

    def step(self) -> None:
        """One brain decision, then 20 ms of physics."""
        action = checked_act(self.brain, self.observe(), self.motors)[0].double().cpu().numpy()
        self._last_action = action
        self.data.ctrl[:] = self.robot.targets_to_ctrl(self.robot.action_to_targets(action))
        mujoco.mj_step(self.model, self.data, self.robot.substeps)
        self.refresh()

    def status(self) -> Status:
        up = float(self.data.xmat[self._trunk].reshape(3, 3)[2, 2])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, up))))
        touching = {
            int(g)
            for c in self.data.contact
            if self._ground in c.geom
            for g in c.geom
            if g != self._ground
        }
        return Status(
            time=float(self.data.time),
            height=float(self.data.xpos[self._trunk, 2]),
            tilt_degrees=tilt,
            feet_down=tuple(f in touching for f in self._feet),
            fallen=tilt > FALLEN_DEGREES,
        )
