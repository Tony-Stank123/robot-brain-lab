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
class Start:
    """How a run begins, relative to standing still at the origin."""

    yaw: float = 0.0  # radians
    joint_offsets: np.ndarray | float = 0.0  # radians, in action order
    lift: float = 0.0  # metres
    velocity: tuple[float, float] = (0.0, 0.0)  # metres per second, along the ground


@dataclass(frozen=True)
class GroundContact:
    feet: tuple[bool, ...]  # in the robot's documented foot order
    trunk: bool  # the body or head
    other: bool  # anything except a foot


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
        self.trunk = self.model.body(PREFIX + self.robot.trunk).id
        self._ground = self.model.geom("terrain").id
        self._feet = [self.model.geom(f"{PREFIX}{f}_foot_collision").id for f in self.robot.feet]
        self.command = (0.0, 0.0, 0.0)  # forward m/s, sideways m/s, turning rad/s
        self.reset()

    @property
    def decision_seconds(self) -> float:
        return self.model.opt.timestep * self.robot.substeps

    def reset(self, start: Start = Start()) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = 0, 0, self.robot.standing_height + start.lift
        self.data.qpos[3:7] = math.cos(start.yaw / 2), 0, 0, math.sin(start.yaw / 2)
        self.data.qpos[self._qpos] = self.robot.standing_pose + start.joint_offsets
        self.data.qvel[:2] = start.velocity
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
            "gravity": -d.xmat[self.trunk].reshape(3, 3)[2],  # "down", as the body feels it
            "joint_positions": d.qpos[self._qpos] - self.robot.standing_pose,
            "joint_speeds": d.qvel[self._qvel],
            "last_action": self._last_action,
            "command": self.command,
        }
        return {k: torch.tensor(v, dtype=torch.float32).unsqueeze(0) for k, v in senses.items()}

    def step(self) -> None:
        """One brain decision, then 20 ms of physics."""
        action = checked_act(self.brain, self.observe(), self.motors)[0].double().cpu().numpy()
        self._last_action = action
        self.data.ctrl[:] = self.robot.targets_to_ctrl(self.robot.action_to_targets(action))
        mujoco.mj_step(self.model, self.data, self.robot.substeps)
        self.refresh()

    def ground_contact(self) -> GroundContact:
        pairs = self.data.contact.geom[(self.data.contact.geom == self._ground).any(axis=1)]
        touching = {int(g) for g in pairs.ravel()} - {self._ground}
        return GroundContact(
            feet=tuple(f in touching for f in self._feet),
            trunk=any(self.model.geom_bodyid[g] == self.trunk for g in touching),
            other=bool(touching - set(self._feet)),
        )

    def body_velocity(self) -> np.ndarray:
        """Velocity of the body as the robot sees it: forward, left, up."""
        return self.data.xmat[self.trunk].reshape(3, 3).T @ self.data.qvel[:3]

    def foot_speeds(self) -> np.ndarray:
        """How fast each foot moves along the ground, in m/s."""
        speeds, velocity = np.zeros(len(self._feet)), np.zeros(6)
        for i, geom in enumerate(self._feet):
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, geom, velocity, 0
            )
            speeds[i] = np.hypot(velocity[3], velocity[4])
        return speeds

    def motor_power(self) -> float:
        """Mechanical power of all motors, in watts, counting braking as effort too."""
        return float(np.abs(self.data.qfrc_actuator * self.data.qvel).sum())

    def status(self) -> Status:
        up = float(self.data.xmat[self.trunk].reshape(3, 3)[2, 2])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, up))))
        return Status(
            time=float(self.data.time),
            height=float(self.data.xpos[self.trunk, 2]),
            tilt_degrees=tilt,
            feet_down=self.ground_contact().feet,
            fallen=tilt > FALLEN_DEGREES,
        )
