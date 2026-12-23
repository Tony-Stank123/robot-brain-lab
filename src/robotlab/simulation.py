"""One machine, one brain, one world, on the CPU. Used for playing and testing."""

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from .brains import Brain, Observation, checked_act
from .flag import steer_to
from .programs import Surroundings
from .robots import Robot, load_robot
from .robots.base import PREFIX
from .worlds import EMPTY, World

FALLEN_DEGREES = 70.0  # the same limit training uses
FLYING_HEIGHTS = (0.3, 3.0)  # metres a flying machine can be asked to hold
BEAMS, BEAM_RANGE = 16, 4.0  # the range finder: how many directions, and how far in metres
SOLID_GROUPS = np.array([1, 0, 0, 0, 0, 0], np.uint8)  # floor and objects, never the machine


def _row(values) -> torch.Tensor:
    return torch.tensor(np.asarray(values), dtype=torch.float32).unsqueeze(0)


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
    def __init__(self, robot: str | Robot, brain: Brain, world: World = EMPTY):
        self.robot = load_robot(robot) if isinstance(robot, str) else robot
        self.brain = brain
        self.world = world
        self.model = self.robot.build_model(world)
        self.data = mujoco.MjData(self.model)
        self.motors = len(self.robot.motors)
        joints = [self.model.joint(PREFIX + j) for j in self.robot.joints]
        self._qpos = np.array([j.qposadr[0] for j in joints], dtype=int)
        self._qvel = np.array([j.dofadr[0] for j in joints], dtype=int)
        self._angles = np.array([j in self.robot.angles for j in self.robot.joints], dtype=bool)
        self.trunk = self.model.body(PREFIX + self.robot.trunk).id
        self._floor = self.model.geom("terrain").id
        fixed = {f"object{i}" for i, _ in world.fixed()} | {"terrain"}
        body_of = self.model.geom_bodyid
        self._ground = [
            g for g in range(self.model.ngeom) if self.model.body(body_of[g]).name in fixed
        ]
        self._own = {
            g
            for g in range(self.model.ngeom)
            if self.model.body(body_of[g]).name.startswith(PREFIX)
        }
        # Some parts may touch the floor without being a foot, such as a ball that slides along
        self._own -= {self.model.geom(PREFIX + g).id for g in self.robot.skids}
        self._feet = [self.model.geom(PREFIX + g).id for g in self.robot.foot_geoms]
        self._gains = {
            name: getattr(self.model, name).copy()
            for name in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange")
        }
        order = self.robot.actuator_order(self.model)
        self._actuator_of = {
            motor: int(np.flatnonzero(order == i)[0]) for i, motor in enumerate(self.robot.motors)
        }
        self.set_grip(world.grip)
        self._gravity = self.model.opt.gravity.copy()
        self._own_mass = float(self.model.body_mass[self.trunk])
        self.load, self.slope = 0.0, 0.0
        self.target_height = self.robot.standing_height  # only used by machines that fly
        self.command = (0.0, 0.0, 0.0)  # forward m/s, sideways m/s, turning rad/s
        self.reset()

    @property
    def decision_seconds(self) -> float:
        return self.model.opt.timestep * self.robot.substeps

    def reset(self, start: Start = Start()) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = 0, 0, self.robot.standing_height + start.lift
        self.data.qpos[3:7] = math.cos(start.yaw / 2), 0, 0, math.sin(start.yaw / 2)
        if self.robot.kind != "wheels":
            self.data.qpos[self._qpos] = self.robot.standing_pose + start.joint_offsets
        self.data.qvel[:2] = start.velocity
        self._last_action = np.zeros(self.motors)
        self.brain.reset()
        self.refresh()

    def refresh(self) -> None:
        """Bring sensors and contacts up to date with the current position."""
        mujoco.mj_forward(self.model, self.data)

    def observe(self) -> Observation:
        d, robot = self.data, self.robot
        senses = {
            "body_velocity": d.sensor(PREFIX + "imu_lin_vel").data,
            "body_rotation": d.sensor(PREFIX + "imu_ang_vel").data,
            "gravity": self._down(),
            "joint_positions": (d.qpos[self._qpos] - robot.standing_pose)[self._angles],
            "joint_speeds": d.qvel[self._qvel],
            "last_action": self._last_action,
            "command": self.wanted(),
            "height_error": [self.target_height - d.xpos[self.trunk, 2]],
        }
        obs = {k: _row(senses[k]) for k in robot.senses}
        if sensors := getattr(self.brain, "sensors", ()):
            world = self.surroundings()
            obs |= {s.name: s.read(world) for s in sensors}
        return obs

    def _down(self) -> np.ndarray:
        """Which way is down, as the body feels it."""
        g = self.model.opt.gravity
        return self.data.xmat[self.trunk].reshape(3, 3).T @ (g / np.linalg.norm(g))

    def surroundings(self) -> Surroundings:
        """What your own sensors can measure. Training builds the same thing in `labenv.py`."""
        d = self.data
        return Surroundings(
            body_position=_row(d.xpos[self.trunk]),
            body_velocity=_row(d.sensor(PREFIX + "imu_lin_vel").data),
            body_rotation=_row(d.sensor(PREFIX + "imu_ang_vel").data),
            gravity=_row(self._down()),
            joint_positions=_row(d.qpos[self._qpos] - self.robot.standing_pose),
            joint_speeds=_row(d.qvel[self._qvel]),
            feet_down=_row(self.ground_contact().feet),
            distances=_row(self.distances()),
            flag=_row(self.to_flag()),
        )

    @property
    def seeks(self) -> bool:
        """Does this brain find its own way to the flag, instead of being steered?"""
        return getattr(self.brain, "seeks_flag", False)

    @property
    def asked(self) -> tuple[float, float, float]:
        """What you ask of it. Nothing, while it is on its way to a flag by itself."""
        return (0.0, 0.0, 0.0) if self.seeks and self.world.flag else self.command

    def to_flag(self) -> np.ndarray:
        """How many metres ahead and to the left the flag is, as seen from the body."""
        if self.world.flag is None:
            return self._pretend_flag() if self.seeks else np.zeros(2)
        axes = self.data.xmat[self.trunk].reshape(3, 3)
        ahead = math.atan2(axes[1, 0], axes[0, 0])
        x, y = np.array(self.world.flag) - self.data.xpos[self.trunk, :2]
        return np.array(
            [math.cos(ahead) * x + math.sin(ahead) * y, math.cos(ahead) * y - math.sin(ahead) * x]
        )

    def _pretend_flag(self) -> np.ndarray:
        """Without a flag, your steering holds one in front of its nose. So you can still drive it."""
        most = np.array(self.robot.steer_limits)
        forward, side, turn = np.array(self.command) / np.where(most > 0, most, 1)
        ahead = math.hypot(forward, 0.5 * turn)
        away = math.copysign(ahead, forward) if forward else ahead
        return 3 * np.array([away * math.cos(turn), away * math.sin(turn) + side])

    def wanted(self) -> tuple[float, ...]:
        """What it is asked to do: your steering, or straight to the flag."""
        if not self.seeks:
            return self.command
        return tuple(steer_to(_row(self.to_flag()), self.robot.steer_limits)[0].tolist())

    def set_grip(self, grip: float) -> None:
        """Make the floor more or less slippery. At 1 the feet decide, exactly as in training."""
        floor, model = self._floor, self.model
        changed = grip != 1
        model.geom_priority[floor] = 2 if changed else 0
        model.geom_condim[floor] = 6 if changed else 3
        model.geom_friction[floor] = (grip, 5e-3, 5e-4) if changed else (1, 5e-3, 1e-4)
        self.grip = grip

    def set_strength(self, limb: str, strength: float) -> None:
        """Weaken one limb's motors. 1 is healthy and 0 is limp."""
        for motor in self.robot.limbs[limb]:
            i = self._actuator_of[motor]
            for name, healthy in self._gains.items():
                getattr(self.model, name)[i] = healthy[i] * strength

    def heal(self) -> None:
        for name, healthy in self._gains.items():
            getattr(self.model, name)[:] = healthy
        self.set_load(0)
        self.set_slope(0)

    def set_load(self, kilograms: float) -> None:
        """Put extra weight on the middle of the body."""
        if kilograms != self.load:
            self.load = kilograms
            self.model.body_mass[self.trunk] = self._own_mass + kilograms
            mujoco.mj_setConst(self.model, mujoco.MjData(self.model))

    def set_slope(self, degrees: float) -> None:
        """Make the whole floor a hill, uphill straight ahead of the start. Below 0 is downhill.

        Tilting gravity instead of the floor is exactly the same for a flat floor without end.
        """
        self.slope = degrees
        self.model.opt.gravity[:] = self._gravity
        if degrees:
            angle, g = math.radians(degrees), float(np.linalg.norm(self._gravity))
            self.model.opt.gravity[:] = -g * math.sin(angle), 0, -g * math.cos(angle)

    def shove(self, sideways: float, forward: float = 0.0) -> None:
        """Knock the body with a sudden change of speed, in m/s, as the machine sees directions."""
        forward_axis = self.data.xmat[self.trunk].reshape(3, 3)[:2, 0]
        forward_axis = forward_axis / (np.linalg.norm(forward_axis) + 1e-9)
        left = np.array([-forward_axis[1], forward_axis[0]])
        self.data.qvel[:2] += forward * forward_axis + sideways * left

    def distances(self) -> np.ndarray:
        """How far away the nearest thing is, in metres, all around. The first beam points ahead."""
        axes = self.data.xmat[self.trunk].reshape(3, 3)
        ahead = math.atan2(axes[1, 0], axes[0, 0])
        start = self.data.xpos[self.trunk] - [0, 0, self.robot.beam_drop]
        found, geom = np.full(BEAMS, BEAM_RANGE), np.zeros(1, np.int32)
        for i in range(BEAMS):
            angle = ahead + 2 * math.pi * i / BEAMS
            way = np.array([math.cos(angle), math.sin(angle), 0.0])
            far = mujoco.mj_ray(self.model, self.data, start, way, SOLID_GROUPS, 1, -1, geom)
            if far >= 0:
                found[i] = min(far, BEAM_RANGE)
        return found

    def step(self) -> None:
        """One brain decision, then 20 ms of physics."""
        action = checked_act(self.brain, self.observe(), self.motors)[0].double().cpu().numpy()
        self._last_action = action
        self.data.ctrl[:] = self.robot.targets_to_ctrl(self.robot.action_to_targets(action))
        mujoco.mj_step(self.model, self.data, self.robot.substeps)
        self.refresh()

    def ground_contact(self) -> GroundContact:
        geoms = self.data.contact.geom
        pairs = geoms[np.isin(geoms, self._ground).any(axis=1)]
        touching = {int(g) for g in pairs.ravel()} & self._own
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
        if self.robot.flies:  # what the rotors do to the air isn't simulated
            return math.nan
        return float(np.abs(self.data.qfrc_actuator * self.data.qvel).sum())

    def status(self) -> Status:
        up = float(self.data.xmat[self.trunk].reshape(3, 3)[2, 2])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, up))))
        contact = self.ground_contact()
        return Status(
            time=float(self.data.time),
            height=float(self.data.xpos[self.trunk, 2]),
            tilt_degrees=tilt,
            feet_down=contact.feet,
            fallen=tilt > FALLEN_DEGREES or (self.robot.flies and contact.other),
        )
