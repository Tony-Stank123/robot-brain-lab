"""Machines described by a folder: a `machine.toml` and a MuJoCo model. No code is run from it."""

import math
import tomllib
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .base import Robot
from .go1 import set_options

_TRANSMISSIONS = {mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtTrn.mjTRN_SITE}


class MachineError(ValueError):
    """A machine folder is wrong. The message is safe to show to a beginner."""


def _read_spec(path: Path, body: str) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(path))
    trunk = spec.body(body)
    if trunk is None:
        raise MachineError(f"{path.name} has no body called '{body}'.")
    for geom in spec.geoms:
        if geom.group == 0:  # group 0 is what the range finder sees: the floor and objects
            geom.group = 1
    have = {s.name for s in spec.sensors}
    if not {"imu_lin_vel", "imu_ang_vel"} <= have:
        trunk.add_site(name="robotlab_imu", group=5)
        for name, kind in (
            ("imu_lin_vel", mujoco.mjtSensor.mjSENS_VELOCIMETER),
            ("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO),
        ):
            if name not in have:
                spec.add_sensor(
                    name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="robotlab_imu"
                )
    return spec


def _numbers(value: Any, count: int, what: str) -> np.ndarray:
    values = [value] * count if isinstance(value, (int, float)) else value
    try:
        out = np.array(values, dtype=float)
    except (TypeError, ValueError):
        raise MachineError(f"{what} must be a number, or a list of {count} numbers.") from None
    if out.shape != (count,) or not np.isfinite(out).all():
        raise MachineError(f"{what} must be a number, or a list of {count} numbers.")
    return out


def _spinning(model: mujoco.MjModel, kind: str, joints: tuple[str, ...]) -> tuple[str, ...]:
    """The joints that turn for ever: wheels, and anything else a motor keeps at a speed."""
    speed = {
        int(model.actuator_trnid[a, 0])
        for a in range(model.nu)
        if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
        and model.actuator_biasprm[a, 2]
        and not model.actuator_biasprm[a, 1]
    }
    return tuple(
        name
        for name in joints
        if not model.joint(name).limited[0]
        and (kind == "wheels" or model.joint(name).id in speed)
        and model.joint(name).type[0] == mujoco.mjtJoint.mjJNT_HINGE
    )


def load_folder(folder: Path) -> Robot:
    """Read and check a machine folder. Every problem is reported in plain words."""
    folder = Path(folder)
    file = folder / "machine.toml"
    try:
        return _load(folder, tomllib.loads(file.read_text(encoding="utf8")))
    except FileNotFoundError:
        raise MachineError(f"There is no machine.toml in {folder.name}.") from None
    except tomllib.TOMLDecodeError as e:
        raise MachineError(f"{folder.name}/machine.toml can't be read: {e}") from None
    except KeyError as e:
        raise MachineError(f"{folder.name}/machine.toml needs a line for {e}.") from None
    except MachineError as e:
        raise MachineError(f"{folder.name}: {e}") from None
    except (TypeError, AttributeError, ValueError) as e:
        raise MachineError(f"{folder.name} can't be used: {e}") from None


def _load(folder: Path, d: dict[str, Any]) -> Robot:
    kind, trunk, motors = d["kind"], d["body"], tuple(d["motors"]["order"])
    if kind not in ("legs", "wheels", "rotors"):
        raise MachineError("kind must be legs, wheels or rotors.")
    model_file = (folder / d["model"]).resolve()
    if folder.resolve() not in model_file.parents or not model_file.exists():
        raise MachineError(f"The model file {d['model']} must be inside the machine's folder.")

    def build_spec() -> mujoco.MjSpec:
        return _read_spec(model_file, trunk)

    model = build_spec().compile()
    if model.njnt == 0 or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise MachineError(f"The body '{trunk}' needs a free joint, so that it can move around.")
    if model.nbody < 2 or model.body(1).name != trunk:
        raise MachineError(f"'{trunk}' must be the first body in the model.")
    if set(model.jnt_type[1:]) - {mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE}:
        raise MachineError("Joints must be hinges or slides. Ball joints aren't supported.")
    if set(model.actuator_trntype) - _TRANSMISSIONS or model.nu == 0:
        raise MachineError("Every motor must act on a joint or a site.")
    targets = {
        (model.site(t) if k == mujoco.mjtTrn.mjTRN_SITE else model.joint(t)).name
        for t, k in zip(model.actuator_trnid[:, 0], model.actuator_trntype, strict=True)
    }
    if targets != set(motors) or len(motors) != model.nu:
        raise MachineError(
            f"The motor order must list each motor's joint or site once: {', '.join(sorted(targets))}."
        )

    joints = tuple(model.joint(j).name for j in range(1, model.njnt))
    rest = d.get("rest_pose", {})
    if unknown := set(rest) - set(joints):
        raise MachineError(f"rest_pose names joints that don't exist: {', '.join(unknown)}.")
    pose = np.array([float(rest.get(j, 0.0)) for j in joints])

    offset = d["motors"].get("offset", 0.0)
    if offset == "hover":
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        offset = float(model.body_mass.sum() * -model.opt.gravity[2] / len(motors))
    elif offset == "rest_pose":
        if set(motors) - set(joints):
            raise MachineError("Only motors on joints can use the resting pose as their offset.")
        offset = [pose[joints.index(m)] for m in motors]
    ground, limbs = d.get("ground", {}), d.get("limbs", {})
    geoms = {model.geom(g).name for g in range(model.ngeom)}
    if missing := set(ground.values()) - geoms:
        raise MachineError(f"[ground] names shapes that don't exist: {', '.join(missing)}.")
    if missing := {m for group in limbs.values() for m in group} - set(motors):
        raise MachineError(f"[limbs] names motors that don't exist: {', '.join(missing)}.")
    height = float(d["height"])
    if not (math.isfinite(height) and 0 < height < 20):
        raise MachineError("height must be from 0 to 20 metres.")
    skids = tuple(d.get("skids", ()))
    if missing := set(skids) - geoms:
        raise MachineError(f"skids names shapes that don't exist: {', '.join(missing)}.")
    limits = _numbers(d.get("steering", {}).get("limits", [1, 0, 1]), 3, "Steering limits")

    return Robot(
        id=folder.name,
        name=str(d["name"]),
        version=int(d.get("version", 1)),
        licence=str(d.get("licence", "Not stated")),
        citation=str(d.get("citation", "")),
        folder=folder,
        kind=kind,
        motors=motors,
        joints=joints,
        trunk=trunk,
        standing_pose=pose,
        action_offset=_numbers(offset, len(motors), "The motor offset"),
        action_scale=_numbers(d["motors"]["scale"], len(motors), "The motor scale"),
        substeps=int(d.get("substeps", 4)),
        standing_height=height,
        feet=tuple(ground),
        foot_names=tuple(ground),
        foot_geoms=tuple(ground.values()),
        skids=skids,
        spins=_spinning(model, kind, joints),
        imported=str(d.get("imported", "")),
        limbs={name: tuple(group) for name, group in limbs.items()},
        beam_drop=float(d.get("beam_drop", 0.0)),
        steer_limits=tuple(limits),
        build_spec=build_spec,
        set_options=set_options,
        pretrained=str(d.get("pretrained", "")),
    )
