"""Every machine must behave the same in play and in training, whatever its brain is made of."""

import mujoco
import numpy as np
import pytest
import torch

pytest.importorskip("mjlab")

from robotlab.blocks import compile_blocks, starter
from robotlab.designs import sensor_text
from robotlab.learned import Extras, LearnedBrain
from robotlab.physics import differences
from robotlab.robots import load_robot
from robotlab.runs import ConfigError, TrainConfig
from robotlab.simulation import Simulation
from robotlab.worlds import Object, World

WORLD = World((Object("wall", 1.5, 0.3, turn=80), Object("box", 0, -1.2, movable=True)))


def instinct(robot):
    return {"name": "starter", "code": compile_blocks(starter(robot), robot), "sensors": {}}


def make_env(config):
    from mjlab.envs import ManagerBasedRlEnv

    from robotlab.labenv import LabEnv
    from robotlab.tasks import task_config

    cfg, _ = task_config(config)
    robot = load_robot(config.robot)
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    return LabEnv(env, robot, Extras(len(robot.motors), config.extras))


@pytest.mark.parametrize("robot", ["drone", "rover"])
def test_physics_is_the_same_as_in_play(robot):
    from mjlab.scene import Scene

    from robotlab.tasks import task_config

    cfg, _ = task_config(TrainConfig(robot=robot, robots=1))
    model = Scene(cfg.scene, device="cpu").compile()
    cfg.sim.mujoco.apply(model)
    ours = load_robot(robot).build_model()
    assert differences(ours, model) == []
    assert ours.nq == model.nq


@pytest.mark.parametrize("robot", ["unitree_go1", "drone", "rover"])
def test_sensors_and_motors_agree_with_play(robot):
    """Copy a training robot's state into play, and compare all a sensor can feel and one step of motion."""
    from robotlab.labenv import read_surroundings

    env = make_env(
        TrainConfig(
            robot=robot, robots=2, sensors={"radar": sensor_text("radar")}, world=WORLD.to_dict()
        )
    )
    inner = env.unwrapped
    machine = load_robot(robot)
    made = torch.Generator().manual_seed(0)
    for _ in range(4):
        env.step(0.3 * torch.randn(2, len(machine.motors), generator=made))

    sim = Simulation(robot, _Fixed(torch.zeros(len(machine.motors))), WORLD)
    d = inner.sim.data
    names = [sim.model.joint(j).name for j in range(sim.model.njnt)]
    theirs = inner.sim.mj_model
    match = {}
    for j in range(theirs.njnt):
        name = theirs.joint(j).name
        match[name if name.startswith("robot/") else name.split("/")[-1]] = j
    for j, name in enumerate(names):
        k = match[name]
        size, dofs = (7, 6) if sim.model.jnt_type[j] == 0 else (1, 1)
        a, b = sim.model.jnt_qposadr[j], theirs.jnt_qposadr[k]
        sim.data.qpos[a : a + size] = d.qpos[0, b : b + size]
        a, b = sim.model.jnt_dofadr[j], theirs.jnt_dofadr[k]
        sim.data.qvel[a : a + dofs] = d.qvel[0, b : b + dofs]
    sim.refresh()
    inner.sim.forward()
    inner.sim.sense()
    inner.scene.update(0.0)
    there, here = read_surroundings(inner, machine), sim.surroundings()
    for name in ("body_velocity", "body_rotation", "gravity", "joint_positions", "joint_speeds"):
        torch.testing.assert_close(getattr(there, name)[:1], getattr(here, name), atol=2e-3, rtol=0)
    torch.testing.assert_close(there.body_position[:1], here.body_position, atol=2e-3, rtol=0)
    torch.testing.assert_close(there.distances[:1], here.distances, atol=0.02, rtol=0)
    assert there.feet_down.shape[1] == here.feet_down.shape[1]

    action = torch.linspace(-0.5, 0.5, len(machine.motors))
    sim.brain.action = action
    sim.step()
    inner.action_manager.process_action(action.expand(2, -1))
    inner.action_manager.apply_action()
    inner.scene.write_data_to_sim()
    order = [theirs.actuator(a).name for a in range(theirs.nu)]
    ours = [sim.model.actuator(a).name for a in range(sim.model.nu)]
    ctrl = dict(zip(order, inner.sim.data.ctrl[0].tolist(), strict=True))
    assert [ctrl[n] for n in ours] == pytest.approx(sim.data.ctrl.tolist(), abs=0.02)
    env.close()


class _Fixed:
    def __init__(self, action):
        self.action = action

    def reset(self, env_ids=None):
        pass

    def act(self, obs):
        return self.action[None]


def test_a_hybrid_plays_exactly_as_it_trained():
    """Feed the training environment's own senses to a brain with the same extras, step by step."""
    config = TrainConfig(robots=4, instinct=instinct("unitree_go1"), rhythm=2.0, memory=2)
    env = make_env(config)
    play = Extras(12, config.extras)
    obs = env.get_observations()
    assert env.get_observations() is obs  # asking twice must not move the clock
    made = torch.Generator().manual_seed(1)
    for _ in range(5):
        parts = torch.split(obs["actor"], list(env.senses.values()), dim=1)
        senses = dict(zip(env.senses, parts, strict=True))
        felt = play.feel({k: senses[k] for k in env.base_senses})
        torch.testing.assert_close(felt["rhythm"], senses["rhythm"])
        torch.testing.assert_close(felt["memory"], senses["memory"])
        torch.testing.assert_close(felt["instinct"], senses["instinct"])
        correction = torch.randn(4, 12, generator=made)
        obs, _, dones, _ = env.step(correction)
        assert not dones.any()
        torch.testing.assert_close(
            play.combine(correction), env.unwrapped.action_manager.action, atol=1e-5, rtol=0
        )
    env.close()


@pytest.mark.parametrize(
    "settings",
    [
        {"robot": "drone"},
        {"robot": "rover", "world": WORLD.to_dict(), "sensors": {"radar": sensor_text("radar")}},
        {
            "instinct": instinct("unitree_go1"),
            "rhythm": 2.0,
            "real_senses": True,
            "injury": "any",
            "memory": 3,
        },
    ],
    ids=["drone", "rover-obstacles-radar", "dog-hybrid-injured"],
)
def test_short_training_makes_a_brain_that_plays(settings, tmp_path):
    from robotlab.train import train

    config = TrainConfig(robots=4, steps=4 * 24 * 2, save_every=1, **settings)
    run = train(config, tmp_path, device="cpu", grade=False)
    brain = LearnedBrain.load(run / "brain.pt")
    sim = Simulation(config.robot, brain, World.from_dict(config.world))
    for _ in range(5):
        sim.step()
    assert np.isfinite(sim.data.qpos).all()
    assert ("body_velocity" in brain.senses) != config.real_senses
    assert brain.has_code == bool(config.sensors or config.instinct)


def test_an_untrained_hybrid_moves_like_its_instinct():
    from mjlab.rl.runner import MjlabOnPolicyRunner  # noqa: F401  (needs the training library)

    from robotlab.programs import CodeBrain

    given = instinct("unitree_go1")
    zero = {"weight": torch.zeros(12, 60), "bias": torch.zeros(12)}
    contents = {
        "senses": load_robot("unitree_go1").senses | {"instinct": 12},
        "extras": {"instinct": given, "scale": 0.5},
        "mean": torch.zeros(1, 60),
        "spread": torch.ones(1, 60),
        "layers": [zero],
        "info": {},
    }
    sims = [
        Simulation("unitree_go1", b) for b in (LearnedBrain(contents), CodeBrain(given["code"], 12))
    ]
    for sim in sims:
        sim.command = (0.5, 0, 0)
        for _ in range(50):
            sim.step()
    np.testing.assert_allclose(sims[0].data.qpos, sims[1].data.qpos, atol=1e-6)


def test_injuries_are_the_same_as_in_play():
    env = make_env(TrainConfig(robots=2, injury="rear left"))
    sim = Simulation("unitree_go1", _Fixed(torch.zeros(12)))
    sim.set_strength("rear left", 0)
    for name in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange"):
        theirs = getattr(env.unwrapped.sim.model, name)[1].cpu().numpy()
        np.testing.assert_allclose(theirs, getattr(sim.model, name), rtol=1e-5)
    assert (sim.model.actuator_gainprm[:, 0] == 0).sum() == 3
    assert mujoco.mjtTrn.mjTRN_JOINT == sim.model.actuator_trntype[0]
    env.close()


def test_wrong_settings_are_explained():
    with pytest.raises(ConfigError, match="rear left"):
        TrainConfig(injury="tail")
    with pytest.raises(ConfigError, match="rhythm"):
        TrainConfig(rhythm=99)


def test_experts_can_change_numbers_but_not_the_physics():
    from robotlab.tasks import expert_settings, task_config

    known = expert_settings("unitree_go1")
    assert known["ppo.algorithm.gamma"] == 0.99 and not any("task.sim" in k for k in known)
    changes = {
        "ppo.algorithm.gamma": 0.9,
        "ppo.actor.hidden_dims": [64, 64],
        "task.rewards.foot_slip.weight": -1,
        "task.rewards.pose.params.std_walking..*(FR|FL|RR|RL)_calf_joint.*": 0.7,
    }
    env, ppo = task_config(TrainConfig(expert=changes))
    assert ppo.algorithm.gamma == 0.9 and tuple(ppo.actor.hidden_dims) == (64, 64)
    assert env.rewards["foot_slip"].weight == -1.0
    assert 0.7 in env.rewards["pose"].params["std_walking"].values()
    for wrong in ({"task.sim.mujoco.timestep": 0.1}, {"ppo.algorithm.gamma": "high"}):
        with pytest.raises(ConfigError):
            task_config(TrainConfig(expert=wrong))


def test_your_own_rewards_give_points():
    """Each reward's points are what its own code says about the same moment."""
    from robotlab.designs import reward_names, reward_text
    from robotlab.labenv import read_surroundings

    rewards = {n: reward_text(n) for n in reward_names()}
    near = World((Object("wall", 0.5, 0.0, turn=90),))
    env = make_env(TrainConfig(robot="rover", robots=2, rewards=rewards, world=near.to_dict()))
    env.step(torch.zeros(2, 4))
    manager = env.unwrapped.reward_manager
    points = dict(zip(manager.active_terms, manager._step_reward.T, strict=True))
    world = read_surroundings(env.unwrapped, load_robot("rover"))
    level = 0.5 * torch.exp(-world.gravity[:, :2].square().sum(1) / 0.05)
    torch.testing.assert_close(points["own_stay_level"], level, atol=0.02, rtol=0)
    assert (points["own_keep_away"] < 0).any()  # it stands right behind a wall
    env.close()
