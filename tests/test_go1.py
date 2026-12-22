import mujoco
import numpy as np

from robotlab.robots import load_robot

MOTORS = [
    f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf")
]


def test_motor_order_is_documented_leg_by_leg():
    assert list(load_robot("unitree_go1").motors) == MOTORS


def test_action_order_reaches_the_matching_actuator():
    """MuJoCo stores the actuators in another order (calves last), so this mapping must be right."""
    robot = load_robot("unitree_go1")
    model = robot.build_model()
    for i, name in enumerate(robot.motors):
        ctrl = robot.targets_to_ctrl(np.eye(12)[i])
        actuator = int(np.flatnonzero(ctrl)[0])
        joint = model.actuator_trnid[actuator, 0]
        assert model.joint(joint).name == f"robot/{name}"


def test_zero_action_means_the_standing_pose():
    robot = load_robot("unitree_go1")
    np.testing.assert_allclose(robot.action_to_targets(np.zeros(12)), robot.standing_pose)


def test_targets_are_not_clipped_because_training_does_not_clip_them():
    robot = load_robot("unitree_go1")
    action = np.full(12, 50.0)
    np.testing.assert_allclose(
        robot.action_to_targets(action), robot.standing_pose + 50 * robot.action_scale
    )


def test_licence_and_citation_ship_with_the_robot():
    robot = load_robot("unitree_go1")
    assert robot.licence == "BSD-3-Clause"
    assert "Unitree" in (robot.folder / "LICENSE").read_text(encoding="utf8")


def test_model_uses_50_decisions_per_second():
    robot = load_robot("unitree_go1")
    model = robot.build_model()
    assert model.opt.timestep * robot.substeps == 0.02
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
