"""What a machine practises in training. The dog uses mjlab's own task, others are built here."""

import dataclasses
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mujoco
import torch
from mjlab.envs.mdp.actions import (
    JointEffortActionCfg,
    JointPositionActionCfg,
    JointVelocityActionCfg,
    SiteEffortActionCfg,
)
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RayCastSensorCfg
from mjlab.utils.noise import UniformNoiseCfg

from .programs import BEAMS, SURROUNDINGS, Moment, Reward
from .robots import load_robot
from .robots.base import PREFIX, Robot
from .runs import STEPS_PER_ROUND, ConfigError, TrainConfig
from .simulation import BEAM_RANGE, FLYING_HEIGHTS
from .worlds import World, add_object

GO1_TASK = "Mjlab-Velocity-Flat-Unitree-Go1"
SENSE_OF_TERM = {  # what mjlab calls our senses
    "base_lin_vel": "body_velocity",
    "base_ang_vel": "body_rotation",
    "projected_gravity": "gravity",
    "joint_pos": "joint_positions",
    "joint_vel": "joint_speeds",
    "actions": "last_action",
    "command": "command",
    "height_error": "height_error",
}
# Strong penalties from the start teach the robot to stand still, because then nothing can go wrong.
# So a goal above 1x starts at 1x, and grows once the robot has had time to learn to walk.
PENALTIES = {
    "action_rate_l2": "smooth",
    "foot_clearance": "high_steps",
    "foot_swing_height": "high_steps",
}


def task_config(config: TrainConfig):
    import mjlab.tasks  # noqa: F401  (registers the tasks)
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    robot = load_robot(config.robot)
    ppo = load_rl_cfg(GO1_TASK)
    env = load_env_cfg(GO1_TASK) if robot.id == "unitree_go1" else _general_task(robot)
    env.scene.num_envs = config.robots
    env.seed = ppo.seed = config.seed
    ppo.num_steps_per_env = STEPS_PER_ROUND
    ppo.max_iterations = config.rounds
    ppo.save_interval = config.save_every
    ppo.upload_model = False

    goals, rewards = config.goals, env.rewards
    for name in ("track_linear_velocity", "track_angular_velocity"):
        rewards[name].weight *= goals["obey"]
    for name, goal in PENALTIES.items():
        if name in rewards:
            rewards[name].weight *= min(goals[goal], 1)
    pushes = env.events["push_robot"].params["velocity_range"]
    for axis, (low, high) in pushes.items():
        pushes[axis] = (low * goals["pushes"], high * goals["pushes"])

    if config.real_senses:  # a real robot can't feel its exact speed. The critic still can
        del env.observations["actor"].terms["base_lin_vel"]
    if config.needs_beams:
        env.scene.sensors = (*env.scene.sensors, _range_finder(robot))
    if config.world:
        _add_world(env, World.from_dict(config.world))
    for name, text in config.rewards.items():
        own = Reward(name, text)
        env.rewards[f"own_{re.sub(r'[^A-Za-z0-9]+', '_', name)}"] = RewardTermCfg(
            func=own_reward, weight=float(own.weight), params={"own": own, "robot": robot}
        )
    if config.injury:
        env.events["injury"] = EventTermCfg(
            func=injure, mode="reset", params={"robot": robot, "limb": config.injury}
        )
    set_expert(env, ppo, config.expert)
    return env, ppo


def own_reward(env, own: Reward, robot: Robot) -> torch.Tensor:
    from .labenv import read_surroundings

    around = read_surroundings(env, robot)
    values = {f: getattr(around, f) for f in SURROUNDINGS}
    values["command"] = env.command_manager.get_command("twist")[:, :3]
    return own.give(Moment(**values, action=env.action_manager.action))


# What the Lab may change. Physics is left out on purpose: training must match what you watch and test.
EXPERT = (
    "task.rewards.",
    "task.events.",
    "task.commands.",
    "task.terminations.",
    "task.episode_length_s",
    "ppo.algorithm.",
    "ppo.actor.hidden_dims",
    "ppo.actor.distribution_cfg.init_std",
    "ppo.critic.hidden_dims",
)


def _children(x: Any) -> list[tuple[Any, Any]]:
    if isinstance(x, dict):
        return list(x.items())
    if dataclasses.is_dataclass(x) and not isinstance(x, (type, Robot)):
        return [(f.name, getattr(x, f.name)) for f in dataclasses.fields(x)]
    return []


def _is_setting(x: Any) -> bool:
    if isinstance(x, (list, tuple)):
        return len(x) > 0 and all(isinstance(v, (bool, int, float)) for v in x)
    return isinstance(x, (bool, int, float))


def _settings(env, ppo) -> dict[str, tuple[Any, Any, Any]]:
    """Path -> (what holds it, its name in there, its value). Names can contain dots themselves."""
    found: dict[str, tuple[Any, Any, Any]] = {}

    def walk(holder: Any, path: str) -> None:
        for name, value in _children(holder):
            here = f"{path}.{name}"
            if not _is_setting(value):
                walk(value, here)
            elif here.startswith(EXPERT):
                found[here] = holder, name, value

    walk(env, "task")
    walk(ppo, "ppo")
    return found


def expert_settings(robot: str) -> dict[str, Any]:
    """Every number the Lab may change for a machine, with its standard value."""
    found = _settings(*task_config(TrainConfig(robot=robot)))
    return {k: list(v) if isinstance(v, tuple) else v for k, (_, _, v) in found.items()}


def set_expert(env, ppo, wanted: dict[str, Any]) -> None:
    known = _settings(env, ppo) if wanted else {}
    for path, value in wanted.items():
        if path not in known:
            raise ConfigError(
                f"There is no setting called '{path}'. `robotlab parameters` lists them all."
            )
        holder, name, old = known[path]
        many = isinstance(old, (list, tuple))
        fits = _is_setting(value) and isinstance(value, (list, tuple)) == many
        if fits and many:
            fits = path.endswith("hidden_dims") or len(value) == len(old)
        if not fits or isinstance(value, bool) != isinstance(old, bool):
            raise ConfigError(f"'{path}' should look like {old!r}, not {value!r}.")
        value = type(old)(value) if many else float(value) if isinstance(old, float) else value
        if isinstance(holder, dict):
            holder[name] = value
        else:
            setattr(holder, name, value)


def _general_task(robot: Robot):
    """Follow speed commands on flat ground, for any machine described by a folder."""
    from mjlab.actuator import XmlActuatorCfg
    from mjlab.actuator.actuator import TransmissionType
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.envs import mdp
    from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

    cfg = make_velocity_env_cfg()
    options = cfg.sim.mujoco
    options.cone, options.impratio, options.ccd_iterations = "elliptic", 10, 50
    cfg.sim.njmax, cfg.sim.nconmax, cfg.sim.contact_sensor_maxmatch = 300, None, 64
    cfg.decimation = robot.substeps
    cfg.scene.terrain.terrain_type, cfg.scene.terrain.terrain_generator = "plane", None
    cfg.scene.sensors = ()

    model = robot.build_spec().compile()
    on_site = model.actuator_trntype[0] == mujoco.mjtTrn.mjTRN_SITE
    cfg.scene.entities = {
        "robot": EntityCfg(
            init_state=EntityCfg.InitialStateCfg(
                pos=(0.0, 0.0, robot.standing_height),
                joint_pos=dict(zip(robot.joints, map(float, robot.standing_pose), strict=True))
                or None,
            ),
            spec_fn=robot.build_spec,
            articulation=EntityArticulationInfoCfg(
                actuators=(
                    XmlActuatorCfg(
                        target_names_expr=robot.motors,
                        transmission_type=TransmissionType.SITE
                        if on_site
                        else TransmissionType.JOINT,
                    ),
                )
            ),
        )
    }
    if not robot.joints:
        cfg.scene.entities["robot"].init_state.joint_pos = {}
        cfg.scene.entities["robot"].init_state.joint_vel = {}

    offset = robot.standing_pose if robot.action_offset is None else robot.action_offset
    numbers: dict[str, Any] = {
        "entity_name": "robot",
        "actuator_names": robot.motors,
        "scale": dict(zip(robot.motors, map(float, robot.action_scale), strict=True)),
        "offset": dict(zip(robot.motors, map(float, offset), strict=True)),
    }
    if on_site:
        action = SiteEffortActionCfg(**numbers)
    elif model.actuator_biasprm[0, 1]:  # pulls towards an angle
        action = JointPositionActionCfg(**numbers, use_default_offset=False)
    elif model.actuator_biasprm[0, 2]:  # holds a speed
        action = JointVelocityActionCfg(**numbers, use_default_offset=False)
    else:
        action = JointEffortActionCfg(**numbers)
    cfg.actions = {"motors": action}

    for group in cfg.observations.values():
        for name in ("height_scan", "foot_height", "foot_air_time", "foot_contact"):
            group.terms.pop(name, None)
        group.terms.pop("foot_contact_forces", None)
        if robot.kind == "wheels":
            group.terms.pop("joint_pos")
        if not robot.joints:
            group.terms.pop("joint_pos", None)
            group.terms.pop("joint_vel")
        if robot.flies:
            group.terms["height_error"] = ObservationTermCfg(func=height_error)
    if robot.flies:
        cfg.observations["actor"].terms["height_error"].noise = UniformNoiseCfg(
            n_min=-0.05, n_max=0.05
        )

    forward, side, turn = robot.steer_limits
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x, twist.ranges.lin_vel_y = (-forward, forward), (-side, side)
    twist.ranges.ang_vel_z = (-turn, turn)
    cfg.curriculum = {}

    body = SceneEntityCfg("robot", body_names=(robot.trunk,))
    cfg.events["base_com"].params["asset_cfg"] = body
    if robot.foot_geoms:
        cfg.events["foot_friction"].params["asset_cfg"].geom_names = robot.foot_geoms
        cfg.scene.sensors = (feet_sensor(robot),)
    else:
        del cfg.events["foot_friction"]
    if not robot.joints:
        del cfg.events["reset_robot_joints"], cfg.events["encoder_bias"]
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.05)

    keep = ["track_linear_velocity", "track_angular_velocity", "upright", "action_rate_l2"]
    if robot.kind == "legs":
        keep += ["pose", "dof_pos_limits"]
        for how, spread in (("standing", 0.1), ("walking", 0.4), ("running", 0.4)):
            cfg.rewards["pose"].params[f"std_{how}"] = {".*": spread}
    cfg.rewards = {name: cfg.rewards[name] for name in keep}
    cfg.rewards["upright"].params["asset_cfg"] = body
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(
            func=mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}
        ),
    }
    if robot.flies:
        cfg.rewards["hold_height"] = RewardTermCfg(func=hold_height, weight=2.0)
        cfg.terminations["hit_the_ground"] = TerminationTermCfg(func=too_low)
        cfg.events["new_height"] = EventTermCfg(func=new_height, mode="reset")
        cfg.events["change_height"] = EventTermCfg(
            func=new_height, mode="interval", interval_range_s=(4.0, 8.0)
        )
        low, high = FLYING_HEIGHTS
        z = cfg.events["reset_base"].params["pose_range"]
        z["z"] = (low + 0.2 - robot.standing_height, (low + high) / 2 - robot.standing_height)
    cfg.viewer.body_name = robot.trunk
    return cfg


def feet_sensor(robot: Robot) -> ContactSensorCfg:
    return ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="geom", pattern=robot.foot_geoms, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )


# Flying machines are asked to hold a height, which changes now and then.


def wanted_height(env) -> torch.Tensor:
    if not hasattr(env, "robotlab_height"):
        env.robotlab_height = torch.ones(env.num_envs, device=env.device)
    return env.robotlab_height


def new_height(env, env_ids) -> None:
    low, high = FLYING_HEIGHTS
    heights = wanted_height(env)
    ids = slice(None) if env_ids is None else env_ids
    heights[ids] = low + (high - low) * torch.rand_like(heights[ids])


def height_error(env) -> torch.Tensor:
    return (wanted_height(env) - env.scene["robot"].data.root_link_pos_w[:, 2])[:, None]


def hold_height(env) -> torch.Tensor:
    return torch.exp(-(height_error(env)[:, 0] ** 2) / 0.1)


def too_low(env) -> torch.Tensor:
    return env.scene["robot"].data.root_link_pos_w[:, 2] < 0.08


# Injuries


@requires_model_fields("actuator_gainprm", "actuator_biasprm", "actuator_forcerange")
def injure(env, env_ids, robot: Robot, limb: str) -> None:
    """Make a limb limp at the start of every try. "any" picks one at random, or sometimes none."""
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    strength = _limb_masks(env, robot)
    if limb == "any":
        rows = strength[torch.randint(len(strength), (len(ids),), device=env.device)]
    else:
        rows = strength[list(robot.limbs).index(limb)].expand(len(ids), -1)
    for name in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange"):
        field = getattr(env.sim.model, name)
        field[ids] = env.sim.get_default_field(name) * rows[..., None]


def _limb_masks(env, robot: Robot) -> torch.Tensor:
    """One row for each limb with 0 at its motors, then a healthy row."""
    if not hasattr(env, "robotlab_limbs"):
        model = env.sim.mj_model
        order = robot.actuator_order(model)
        rows = [
            [0.0 if robot.motors[i] in motors else 1.0 for i in order]
            for motors in robot.limbs.values()
        ]
        env.robotlab_limbs = torch.tensor([*rows, [1.0] * model.nu], device=env.device)
    return env.robotlab_limbs


# The range finder


@dataclass
class _Fan:
    """The same 16 beams as `Simulation.distances()`."""

    drop: float

    def generate_rays(self, mj_model, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        angle = torch.arange(BEAMS, device=device) * 2 * math.pi / BEAMS
        flat = torch.zeros_like(angle)
        ways = torch.stack([torch.cos(angle), torch.sin(angle), flat], dim=1)
        starts = torch.stack([flat, flat, flat - self.drop], dim=1)
        return starts, ways


def _range_finder(robot: Robot) -> RayCastSensorCfg:
    return RayCastSensorCfg(
        name="range_finder",
        frame=ObjRef(type="body", name=robot.trunk, entity="robot"),
        pattern=_Fan(robot.beam_drop),
        ray_alignment="yaw",
        max_distance=BEAM_RANGE,
        include_geom_groups=(0,),
    )


# Obstacles


def _add_world(env, world: World) -> None:
    """Every robot gets the same world. They share one place, but can't touch each other."""
    from mjlab.entity import EntityCfg
    from mjlab.envs import mdp

    env.scene.env_spacing = 0.0
    env.sim.njmax, env.sim.nconmax = 600, 80
    before: Callable | None = env.scene.spec_fn

    def add_fixed(spec: mujoco.MjSpec) -> None:
        if before:
            before(spec)
        for i, thing in world.fixed():
            add_object(spec, i, thing)
        if world.grip != 1:
            floor = next(g for g in spec.geoms if g.name == "terrain")
            floor.priority, floor.condim = 2, 6
            floor.friction = [world.grip, 5e-3, 5e-4]

    env.scene.spec_fn = add_fixed
    for i, thing in world.movable():

        def build(i=i, thing=thing) -> mujoco.MjSpec:
            spec = mujoco.MjSpec()
            add_object(spec, i, thing)
            return spec

        half = math.radians(thing.turn) / 2
        env.scene.entities[f"thing{i}"] = EntityCfg(
            spec_fn=build,
            init_state=EntityCfg.InitialStateCfg(
                pos=(thing.x, thing.y, 0.0), rot=(math.cos(half), 0.0, 0.0, math.sin(half)),
                joint_pos={}, joint_vel={},
            ),
        )  # fmt: skip
        env.events[f"put_back_thing{i}"] = EventTermCfg(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg(f"thing{i}"),
            },
        )


__all__ = ["PENALTIES", "PREFIX", "SENSE_OF_TERM", "task_config"]
