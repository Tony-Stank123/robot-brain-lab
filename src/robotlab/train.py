"""Train a walking brain on the graphics card.

The task (senses, rewards, random pushes and slippery floors) is mjlab's Go1 flat-ground task, used
as it ships. The learning method is PPO from RSL-RL. This file runs them, and writes our own brain
files and run records. Nothing is sent to the internet.
"""

import contextlib
import dataclasses
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")  # mjlab would otherwise log to a cloud service

import torch
from rsl_rl.utils.log_writer import LogWriter

from .learned import LearnedBrain, brain_from_actor
from .runs import (
    STEPS_PER_ROUND,
    MetricsFile,
    TrainConfig,
    TrainingLock,
    load_config,
    new_run,
    replace_file,
    set_status,
    write_json,
    write_manifest,
)

# Strong penalties from the start teach the robot to stand still, because then nothing can go wrong.
# So a goal above 1x starts at 1x, and grows once the robot has had time to learn to walk.
PENALTIES = {
    "action_rate_l2": "smooth",
    "foot_clearance": "high_steps",
    "foot_swing_height": "high_steps",
}
PHASE_IN_STEPS = (12_000_000, 20_000_000)
ROUNDS_PER_TRY = 42  # a full 20-second try, at 50 decisions a second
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

    goals, rewards = config.goals, env.rewards
    for name in ("track_linear_velocity", "track_angular_velocity"):
        rewards[name].weight *= goals["obey"]
    for name, goal in PENALTIES.items():
        rewards[name].weight *= min(goals[goal], 1)
    pushes = env.events["push_robot"].params["velocity_range"]
    for axis, (low, high) in pushes.items():
        pushes[axis] = (low * goals["pushes"], high * goals["pushes"])
    return env, ppo


def penalty_scale(goal: float, steps: int) -> float:
    """How far a penalty has grown after this much practice, relative to where it starts."""
    first, last = PHASE_IN_STEPS
    return 1 + max(goal - 1, 0) * min(max((steps - first) / (last - first), 0), 1)


class Paused(Exception):
    """Training was asked to pause, and everything has been saved."""


class Metrics(LogWriter):
    """Receives numbers from RSL-RL, saves them, and shows short progress lines."""

    def __init__(self, log_dir: str, config: TrainConfig, screen, first_round: int = 0):
        self._file = MetricsFile(Path(log_dir) / "metrics.jsonl", keep_rounds=first_round)
        self._config, self._screen, self._first = config, screen, first_round
        self._start, self._shown = time.monotonic(), 0.0

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        if tag.endswith("/time"):
            return  # these repeat other numbers, counted in seconds instead of rounds
        self._file.add(tag, scalar_value, global_step)

    def end_round(self) -> None:
        if self._first and self._file.row["round"] < self._first + ROUNDS_PER_TRY:
            self._file.row["warming_up"] = True  # tries cut short by the restart score too low
        self._show(self._file.row)
        self._file.flush()

    def _show(self, row: dict) -> None:
        now, done = time.monotonic(), row["round"] + 1
        if done < self._config.rounds and now - self._shown < 10:
            return
        self._shown = now
        left = (now - self._start) / (done - self._first) * (self._config.rounds - done)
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
        self._file.close()


def _runner(
    env, ppo: dict, run: Path, config: TrainConfig, physics: str, device: str, should_pause
):
    from mjlab.rl.runner import MjlabOnPolicyRunner

    class Runner(MjlabOnPolicyRunner):
        def save(self, path=None, infos=None) -> None:
            steps = (self.current_learning_iteration + 1) * config.robots * STEPS_PER_ROUND
            contents = brain_from_actor(
                self.alg.get_policy().state_dict(),
                robot=config.robot,
                physics=physics,
                steps=steps,
                seed=config.seed,
                run=run.name,
            )
            new = run / "saving.new"
            super().save(str(new), infos)  # everything needed to continue later
            replace_file(new, run / "resume.pt")
            LearnedBrain(contents).save(new)
            shutil.copyfile(new, run / "brain.pt")
            replace_file(new, run / "checkpoints" / f"step_{steps:010d}.pt")

        def learn(self, *args, **kwargs) -> None:
            log = self.logger.log
            rewards = self.env.unwrapped.reward_manager
            start = {n: rewards.get_term_cfg(n).weight for n in PENALTIES}

            def grow_penalties(rounds: int) -> None:
                steps = rounds * config.robots * STEPS_PER_ROUND
                for name, goal in PENALTIES.items():
                    scale = penalty_scale(config.goals[goal], steps)
                    rewards.get_term_cfg(name).weight = start[name] * scale

            grow_penalties(self.current_learning_iteration)

            def log_then_check(**numbers) -> None:
                log(**numbers)
                self.logger.writer.end_round()
                grow_penalties(numbers["it"] + 1)
                if numbers["it"] + 1 < config.rounds and should_pause():
                    self.save()
                    raise Paused

            self.logger.log = log_then_check
            super().learn(*args, **kwargs)

    return Runner(env, ppo, str(run), device)


def train(config: TrainConfig, folder: Path, device: str = "cuda:0", grade: bool = True) -> Path:
    """Train one brain and return its run folder. The newest brain is always `brain.pt`."""
    run = new_run(config, folder)
    run_training(run, device, grade=grade)
    return run


def run_training(
    run: Path,
    device: str = "cuda:0",
    should_pause: Callable[[], bool] = lambda: False,
    grade: bool = True,
) -> None:
    """Start the training described in a run folder, or continue it from where it was saved."""
    screen = sys.stdout
    try:
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("Training needs an NVIDIA graphics card, and none was found.")
        with (
            TrainingLock(run.parent, run.name),
            (run / "train.log").open("a", encoding="utf8") as log,
            contextlib.redirect_stdout(log),
        ):
            if not (run / "manifest.json").exists():
                write_manifest(run)
            set_status(run, "running")
            if grade:
                _start_grader(run)
            _train(load_config(run), run, screen, device, should_pause)
    except Paused:
        set_status(run, "paused")
    except KeyboardInterrupt:
        set_status(run, "stopped", "Stopped by the user.")
        raise
    except BaseException as e:
        set_status(run, "failed", _plain(e))
        raise
    else:
        set_status(run, "done")


def _plain(e: BaseException) -> str:
    if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
        return "The graphics card ran out of memory. Close games and other heavy programs, then try again."
    return f"{type(e).__name__}: {e}"


def _start_grader(run: Path) -> None:
    """Test every saved brain in a separate, low-priority program, so training isn't slowed down."""
    flags = 0
    if os.name == "nt":
        flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
    subprocess.Popen(
        [sys.executable, "-m", "robotlab.grade", str(run)],
        creationflags=flags,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _train(config: TrainConfig, run: Path, screen, device: str, should_pause) -> None:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends

    from .physics import physics_hash
    from .robots import load_robot

    saved = run / "resume.pt"
    first = 0
    if saved.exists():
        first = torch.load(saved, map_location="cpu", weights_only=False)["iter"] + 1
    if first >= config.rounds:
        return
    env_config, ppo_config = task_config(config)
    ppo = dataclasses.asdict(ppo_config)
    write_json(run / "task.json", {"task": dataclasses.asdict(env_config), "ppo": ppo})
    ppo["logger"] = {
        "class_name": Metrics,
        "config": config,
        "screen": screen,
        "first_round": first,
    }
    configure_torch_backends()
    env_config.seed = config.seed + first  # don't replay the same random numbers after a pause
    torch.manual_seed(env_config.seed)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_config, device=device))
    runner = None
    try:
        physics = physics_hash(load_robot(config.robot).build_model())
        runner = _runner(env, ppo, run, config, physics, device, should_pause)
        if first:
            runner.load(str(saved), map_location=device)
            runner.current_learning_iteration = first
        runner.learn(config.rounds - first, init_at_random_ep_len=True)
    finally:
        if runner is not None and runner.logger.writer is not None:
            runner.logger.writer.stop()
        env.close()
