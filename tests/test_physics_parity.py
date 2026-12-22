"""Playing and training must use the same physics. Compares our model with the one mjlab trains on."""

import mujoco
import numpy as np
import pytest

from robotlab.physics import differences, physics_hash
from robotlab.robots import load_robot


@pytest.fixture(scope="module")
def training_model():
    pytest.importorskip("mjlab")
    import mjlab.tasks  # noqa: F401
    from mjlab.scene import Scene
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Mjlab-Velocity-Flat-Unitree-Go1")
    cfg.scene.num_envs = 1
    model = Scene(cfg.scene, device="cpu").compile()
    cfg.sim.mujoco.apply(model)
    return model


def test_play_model_matches_training_model(training_model):
    assert differences(load_robot("unitree_go1").build_model(), training_model) == []


def test_difference_check_notices_changed_friction(training_model):
    model = load_robot("unitree_go1").build_model()
    foot = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "robot/FR_foot_collision")
    model.geom_friction[foot, 0] = 0.3
    assert any("geom_friction" in d for d in differences(model, training_model))


def test_hash_is_stable_and_changes_with_physics():
    a, b = (load_robot("unitree_go1").build_model() for _ in range(2))
    assert physics_hash(a) == physics_hash(b)
    b.opt.timestep = 0.004
    assert physics_hash(a) != physics_hash(b)


def test_hash_ignores_looks():
    a, b = (load_robot("unitree_go1").build_model() for _ in range(2))
    b.geom_rgba[:] = np.array([1, 0, 0, 1])
    assert physics_hash(a) == physics_hash(b)
