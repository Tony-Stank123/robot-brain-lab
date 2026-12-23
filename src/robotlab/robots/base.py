"""What the rest of the app needs to know about a machine: a dog, a drone, a rover, or your own."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import mujoco
import numpy as np

PREFIX = "robot/"


@dataclass(frozen=True)
class Robot:
    """Every motor follows one rule: command = offset + scale * action. So an action of 0 means "rest".

    What a command does depends on the motor: hold an angle, spin at a speed, or push with a force.
    """

    id: str
    name: str
    version: int
    licence: str
    citation: str
    folder: Path
    motors: tuple[str, ...]  # the documented action order. Joint names, or site names for rotors
    trunk: str
    standing_height: float  # metres, centre of the body at the start
    substeps: int  # physics steps per brain decision
    action_scale: np.ndarray = field(repr=False)
    build_spec: Callable[[], mujoco.MjSpec] = field(repr=False)
    set_options: Callable[[mujoco.MjOption], None] = field(repr=False)
    kind: str = "legs"  # legs, wheels or rotors
    joints: tuple[str, ...] = ()  # every joint that moves
    standing_pose: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)  # per joint
    action_offset: np.ndarray | None = field(default=None, repr=False)  # None: the standing pose
    feet: tuple[str, ...] = ()  # short names of the parts meant to touch the ground
    foot_geoms: tuple[str, ...] = ()
    foot_names: tuple[str, ...] = ()  # the same, in plain words
    skids: tuple[str, ...] = ()  # other shapes that may touch the ground
    spins: tuple[str, ...] = ()  # joints that turn for ever, so their angle means nothing
    imported: str = ""  # the day it was brought in, for machines made for other programs
    limbs: dict[str, tuple[str, ...]] = field(
        default_factory=dict
    )  # what can break, and its motors
    beam_drop: float = 0.0  # metres the range finder sits below the body's centre
    steer_limits: tuple[float, float, float] = (1.0, 1.0, 0.5)  # forward, sideways, turn
    pretrained: str = ""  # what the pre-trained brain in brains/walker.pt went through

    @property
    def flies(self) -> bool:
        return self.kind == "rotors"

    @property
    def angles(self) -> tuple[str, ...]:
        """The joints with an angle that means something. Wheels can turn for ever."""
        return tuple(j for j in self.joints if j not in self.spins)

    @property
    def pretrained_path(self) -> Path:
        return self.folder / "brains" / "walker.pt"

    @property
    def senses(self) -> dict[str, int]:
        """What a brain can feel, in the order training feeds it in, with the size of each."""
        sizes = {
            "body_velocity": 3,
            "body_rotation": 3,
            "gravity": 3,
            "joint_positions": len(self.angles),
            "joint_speeds": len(self.joints),
            "last_action": len(self.motors),
            "command": 3,
            "height_error": 1 if self.flies else 0,
        }
        return {name: size for name, size in sizes.items() if size}

    def build_model(self, world=None) -> mujoco.MjModel:
        """The machine on flat ground, plus any objects. Without objects it equals the training model."""
        scene = mujoco.MjSpec()
        ground = scene.worldbody.add_body(name="terrain")
        ground.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.01])
        scene.attach(self.build_spec(), prefix=PREFIX, frame=scene.worldbody.add_frame())
        if world is not None:
            world.add_to(scene)
        model = scene.compile()
        self.set_options(model.opt)
        return model

    @cached_property
    def _actuator_order(self) -> np.ndarray:
        return self.actuator_order(self.build_model())

    def actuator_order(self, model: mujoco.MjModel) -> np.ndarray:
        """For each of MuJoCo's actuators, which of our motors it is."""
        names = []
        for target, kind in zip(model.actuator_trnid[:, 0], model.actuator_trntype, strict=True):
            site = kind == mujoco.mjtTrn.mjTRN_SITE
            name = (model.site(target) if site else model.joint(target)).name
            names.append(name.removeprefix(PREFIX))
        return np.array([self.motors.index(n) for n in names])

    def action_to_targets(self, action: np.ndarray) -> np.ndarray:
        """Turn action numbers into motor commands.

        Not clipped to the joint limits, because training does not clip either. The motors'
        torque limits are part of the physics model.
        """
        offset = self.standing_pose if self.action_offset is None else self.action_offset
        return offset + self.action_scale * action

    def targets_to_ctrl(self, targets: np.ndarray) -> np.ndarray:
        """Reorder from our action order to MuJoCo's actuator order, which can differ."""
        return targets[self._actuator_order]
