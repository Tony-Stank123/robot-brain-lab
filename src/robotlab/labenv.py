"""The training environment, plus what a brain has besides its network.

It sits between mjlab and the learning method. After every step it adds the extra senses, and before every
step it turns the network's output into motor commands. `LearnedBrain` does the same when playing.
"""

import torch
from mjlab.rl import RslRlVecEnvWrapper
from tensordict import TensorDict

from .learned import Extras
from .programs import BEAMS, Surroundings
from .robots.base import Robot
from .simulation import BEAM_RANGE
from .tasks import SENSE_OF_TERM, to_flag


def read_surroundings(env, robot: Robot) -> Surroundings:
    """What your sensors can measure, for every robot. `Simulation.surroundings()` is the same for play."""
    data, sensors = env.scene["robot"].data, env.scene.sensors
    n, device = env.num_envs, env.device
    if "range_finder" in sensors:
        beams = sensors["range_finder"].data.distances
        beams = torch.where(beams < 0, BEAM_RANGE, beams).clamp(max=BEAM_RANGE)
    else:
        beams = torch.full((n, BEAMS), BEAM_RANGE, device=device)
    feet = torch.zeros((n, len(robot.foot_geoms)), device=device)
    if "feet_ground_contact" in sensors:
        feet = (sensors["feet_ground_contact"].data.found.reshape(n, -1) > 0).float()
    rest = torch.tensor(robot.standing_pose, dtype=torch.float32, device=device)
    return Surroundings(
        body_position=data.root_link_pos_w - env.scene.env_origins,
        body_velocity=sensors["robot/imu_lin_vel"].data,
        body_rotation=sensors["robot/imu_ang_vel"].data,
        gravity=data.projected_gravity_b,
        joint_positions=data.joint_pos - rest,
        joint_speeds=data.joint_vel,
        feet_down=feet,
        distances=beams,
        flag=to_flag(env),
    )


class LabEnv(RslRlVecEnvWrapper):
    def __init__(self, env, robot: Robot, extras: Extras):
        self.robot, self.extras = robot, extras
        manager = env.unwrapped.observation_manager
        names = manager.active_terms["actor"]
        sizes = [dim[-1] for dim in manager.group_obs_term_dim["actor"]]
        self.base_senses = {SENSE_OF_TERM[n]: s for n, s in zip(names, sizes, strict=True)}
        self._last: TensorDict | None = None
        super().__init__(env)
        self.extras.reset()

    @property
    def senses(self) -> dict[str, int]:
        """Everything the network feels, in order."""
        return self.base_senses | self.extras.sizes

    def _with_extras(self, obs: TensorDict) -> TensorDict:
        if not self.extras.sizes:
            return obs
        parts = torch.split(obs["actor"], list(self.base_senses.values()), dim=1)
        senses = dict(zip(self.base_senses, parts, strict=True))
        if self.extras.all_sensors:
            world = read_surroundings(self.unwrapped, self.robot)
            senses |= {s.name: s.read(world) for s in self.extras.all_sensors}
        extra = self.extras.feel(senses)
        more = torch.cat([extra[name] for name in self.extras.sizes], dim=1)
        return TensorDict(
            {name: torch.cat([obs[name], more], dim=1) for name in ("actor", "critic")},
            batch_size=obs.batch_size,
        )

    def get_observations(self) -> TensorDict:
        # Asked for more than once before the first step. Clocks and memories must only move on once.
        if self._last is None:
            self._last = self._with_extras(super().get_observations())
        return self._last

    def step(self, actions: torch.Tensor):
        obs, reward, dones, info = super().step(self.extras.combine(actions))
        finished = dones.nonzero()[:, 0]
        if len(finished):
            self.extras.reset(finished)
        self._last = self._with_extras(obs)
        if self.extras.instinct:
            info.setdefault("log", {})["Hybrid/clipped"] = self.extras.clipped
        return self._last, reward, dones, info
