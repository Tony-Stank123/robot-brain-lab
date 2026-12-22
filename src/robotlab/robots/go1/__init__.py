"""Unitree Go1 on flat ground.

These numbers copy mjlab 1.6.2's Go1 flat-ground task, which we train with.
tests/test_physics_parity.py fails if the two ever drift apart.
"""

from pathlib import Path

import mujoco
import numpy as np

from ..base import Robot

FOLDER = Path(__file__).parent
LEGS = ("FR", "FL", "RR", "RL")
LEG_NAMES = ("front right", "front left", "rear right", "rear left")
MOTORS = tuple(f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf"))

# Motors act like springs pulling each joint to its target angle: 10 Hz, heavily damped.
_ROTOR_INERTIA = 0.000111842
_FREQUENCY = 10 * 2.0 * 3.1415926535
_DAMPING_RATIO = 2.0


def _motor(gear: float, max_torque: float) -> dict[str, float]:
    inertia = _ROTOR_INERTIA * gear**2
    return {
        "armature": inertia,
        "kp": inertia * _FREQUENCY**2,
        "kd": 2 * _DAMPING_RATIO * inertia * _FREQUENCY,
        "torque": max_torque,
    }


HIP = THIGH = _motor(gear=6, max_torque=23.7)
CALF = _motor(gear=9, max_torque=35.55)
_MOTOR = {"hip": HIP, "thigh": THIGH, "calf": CALF}


def _standing(joint: str) -> float:
    leg, part, _ = joint.split("_")
    return {"hip": 0.1 if leg[1] == "R" else -0.1, "thigh": 0.9, "calf": -1.8}[part]


STANDING_POSE = np.array([_standing(m) for m in MOTORS])
ACTION_SCALE = np.array(
    [0.25 * _MOTOR[p]["torque"] / _MOTOR[p]["kp"] for p in ("hip", "thigh", "calf")] * 4
)
STANDING_HEIGHT = 0.278


def build_spec() -> mujoco.MjSpec:
    robot = mujoco.MjSpec.from_file(str(FOLDER / "go1.xml"))
    for geom in robot.geoms:
        if not geom.name:
            continue  # visual only
        foot = geom.name.endswith("_foot_collision")
        geom.solref = [0.01, 1]
        geom.condim = 6 if foot else 1
        geom.priority = 1 if foot else 0
        if foot:
            geom.friction = [1, 5e-3, 5e-4]
    # Training adds hips and thighs first, then calves. We keep that order.
    for joint in [m for m in MOTORS if "calf" not in m] + [m for m in MOTORS if "calf" in m]:
        motor = _MOTOR[joint.split("_")[1]]
        robot.joint(joint).armature = motor["armature"]
        actuator = robot.add_actuator(name=joint, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.dyntype = mujoco.mjtDyn.mjDYN_NONE
        actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        actuator.gainprm[0] = motor["kp"]
        actuator.biasprm[1] = -motor["kp"]
        actuator.biasprm[2] = -motor["kd"]
        reach = motor["torque"] / motor["kp"]  # target offset that gives full torque
        low, high = robot.joint(joint).range
        actuator.ctrlrange = [low - reach, high + reach]  # information only: not enforced
        actuator.ctrllimited = False
        actuator.forcelimited = True
        actuator.forcerange = [-motor["torque"], motor["torque"]]
    return robot


def set_options(opt: mujoco.MjOption) -> None:
    opt.timestep = 0.005
    opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    opt.jacobian = mujoco.mjtJacobian.mjJAC_AUTO
    opt.iterations, opt.ls_iterations, opt.ccd_iterations = 10, 20, 50
    opt.tolerance, opt.ls_tolerance, opt.impratio = 1e-8, 0.01, 10


GO1 = Robot(
    id="unitree_go1",
    name="Unitree Go1",
    version=1,
    licence="BSD-3-Clause",
    citation=(
        "Zakka, K., Tassa, Y., and MuJoCo Menagerie Contributors. MuJoCo Menagerie: "
        "A collection of high-quality simulation models for MuJoCo. 2022."
    ),
    folder=FOLDER,
    motors=MOTORS,
    joints=MOTORS,
    feet=LEGS,
    foot_geoms=tuple(f"{leg}_foot_collision" for leg in LEGS),
    foot_names=LEG_NAMES,
    limbs={
        name: tuple(m for m in MOTORS if m.startswith(leg))
        for leg, name in zip(LEGS, LEG_NAMES, strict=True)
    },
    trunk="trunk",
    standing_pose=STANDING_POSE,
    action_scale=ACTION_SCALE,
    substeps=4,
    standing_height=STANDING_HEIGHT,
    build_spec=build_spec,
    set_options=set_options,
    beam_drop=0.15,
    pretrained=(
        "Trained before you opened the app: 30 million steps, about 11 minutes on a laptop graphics "
        "card. It passed the walking test in 10 of 10 trials."
    ),
)
