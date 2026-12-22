"""Train a walking brain on the graphics card.

The task (senses, rewards, random pushes and slippery floors) is mjlab's Go1 flat-ground task, used
as it ships. The learning method is PPO from RSL-RL. This file runs them, and writes our own brain
files and run records. Nothing is sent to the internet.
"""

import contextlib
import dataclasses
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")  # mjlab would otherwise log to a cloud service

import torch
from rsl_rl.utils.log_writer import LogWriter

from .learned import LearnedBrain, brain_from_actor
from .runs import STEPS_PER_ROUND, MetricsFile, TrainConfig, new_run, set_status, write_json

TASKS = {"unitree_go1": "Mjlab-Velocity-Flat-Unitree-Go1"}


def task_config(config: TrainConfig):
    import mjlab.tasks  # noqa: F401  (registers the tasks)
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    env, ppo = load_env_cfg(TASKS[config.robot]), load_rl_cfg(TASKS[config.robot])
    env.scene.num_envs = config.robots
    env.seed = ppo.seed = config.seed
    ppo.num_steps_per_env = STEPS_PER_ROUND
    ppo.max_iterations = config.rounds
    ppo.save_interval = config.save_every
    ppo.upload_model = False
    return env, ppo


class Metrics(LogWriter):
    """Receives numbers from RSL-RL, saves them, and shows short progress lines."""

    def __init__(self, log_dir: str, config: TrainConfig, screen):
        self._file = MetricsFile(Path(log_dir) / "metrics.jsonl")
        self._config, self._screen = config, screen
        self._start, self._shown = time.monotonic(), 0.0

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        if tag.endswith("/time"):
            return  # these repeat other numbers, counted in seconds instead of rounds
        row = self._file.row
        if row and row["round"] != global_step:
            self._show(row)
        self._file.add(tag, scalar_value, global_step)

    def _show(self, row: dict, last: bool = False) -> None:
        now, done = time.monotonic(), row["round"] + 1
        if not last and now - self._shown < 10:
            return
        self._shown = now
        elapsed = now - self._start
        left = elapsed / done * (self._config.rounds - done)
        reward, length = row.get("Train/mean_reward"), row.get("Train/mean_episode_length")
        score = (
            ""
            if reward is None
            else f"score {reward:6.1f}   stays up {length / 50:4.1f} of 20 s   "
        )
        print(
            f"round {done:4d}/{self._config.rounds}   {score}"
            f"{row['Perf/total_fps'] / 1000:.1f}k steps/s   {left / 60:.1f} min left",
            file=self._screen,
            flush=True,
        )

    def stop(self) -> None:
        if self._file.row:
            self._show(self._file.row, last=True)
        self._file.close()


def _runner(env, ppo: dict, run: Path, config: TrainConfig, physics: str, device: str):
    from mjlab.rl.runner import MjlabOnPolicyRunner

    class Runner(MjlabOnPolicyRunner):
        def save(self, path, infos=None) -> None:
            steps = (self.current_learning_iteration + 1) * config.robots * STEPS_PER_ROUND
            contents = brain_from_actor(
                self.alg.get_policy().state_dict(),
                robot=config.robot,
                physics=physics,
                steps=steps,
                seed=config.seed,
                run=run.name,
            )
            checkpoint = run / "checkpoints" / f"step_{steps:010d}.pt"
            LearnedBrain(contents).save(checkpoint)
            shutil.copyfile(checkpoint, run / "brain.pt")
            super().save(str(run / "resume.pt"), infos)  # everything needed to continue later

    return Runner(env, ppo, str(run), device)


def train(config: TrainConfig, folder: Path, device: str = "cuda:0") -> Path:
    """Train one brain and return its run folder. The newest brain is always `brain.pt`."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Training needs an NVIDIA graphics card, and none was found.")
    run, screen = new_run(config, folder), sys.stdout
    try:
        with (run / "train.log").open("w", encoding="utf8") as log, contextlib.redirect_stdout(log):
            _train(config, run, screen, device)
    except KeyboardInterrupt:
        set_status(run, "stopped", "Stopped by the user.")
        raise
    except BaseException as e:
        set_status(run, "failed", f"{type(e).__name__}: {e}")
        raise
    set_status(run, "done")
    return run


def _train(config: TrainConfig, run: Path, screen, device: str) -> None:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends

    from .physics import physics_hash
    from .robots import load_robot

    env_config, ppo_config = task_config(config)
    ppo = dataclasses.asdict(ppo_config)
    write_json(run / "task.json", {"task": dataclasses.asdict(env_config), "ppo": ppo})
    ppo["logger"] = {"class_name": Metrics, "config": config, "screen": screen}
    configure_torch_backends()
    torch.manual_seed(config.seed)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_config, device=device))
    try:
        physics = physics_hash(load_robot(config.robot).build_model())
        runner = _runner(env, ppo, run, config, physics, device)
        runner.learn(config.rounds, init_at_random_ep_len=True)
    finally:
        env.close()
