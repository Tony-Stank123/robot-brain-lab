"""Train a brain on the graphics card.

What is practised is described in `tasks.py`. The learning method is PPO from RSL-RL. This file runs
them, and writes our own brain files and run records. Nothing is sent to the internet.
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

from .learned import EPSILON, LearnedBrain, brain_from_actor, graft, read_brain
from .runs import (
    STEPS_PER_ROUND,
    ConfigError,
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

PHASE_IN_STEPS = (12_000_000, 20_000_000)
SEEN = 100_000_000  # as if it had seen this many moments, so that it keeps its sense of scale
CAREFUL = 0.4  # how much a brain that already works tries out, compared with 1 for a new one
ROUNDS_PER_TRY = 42  # a full 20-second try, at 50 decisions a second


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

    from .tasks import PENALTIES

    class Runner(MjlabOnPolicyRunner):
        def save(self, path=None, infos=None) -> None:
            steps = (self.current_learning_iteration + 1) * config.robots * STEPS_PER_ROUND
            contents = brain_from_actor(
                self.alg.get_policy().state_dict(),
                env.senses,
                env.extras.settings,
                robot=config.robot,
                physics=physics,
                steps=steps,
                seed=config.seed,
                run=run.name,
                **({"task": "flag", "world": config.world} if config.task == "flag" else {}),
            )
            new = run / "saving.new"
            super().save(str(new), infos)  # everything needed to continue later
            replace_file(new, run / "resume.pt")
            LearnedBrain(contents).save(new)
            shutil.copyfile(new, run / "brain.pt")
            replace_file(new, run / "checkpoints" / f"step_{steps:010d}.pt")

        def count_tries(self, round_: int) -> None:
            """How many tries from the start reached the flag in this round, and how fast."""
            tally = getattr(self.env.unwrapped, "robotlab_tally", None)
            if tally is None:
                return
            tries, there, seconds = tally.tolist()
            tally.zero_()
            if tries:
                self.logger.writer.add_scalar("Flag/tries", tries, round_)
                self.logger.writer.add_scalar("Flag/reached", there / tries, round_)
            if there:
                self.logger.writer.add_scalar("Flag/seconds", seconds / there, round_)

        def learn(self, *args, **kwargs) -> None:
            log = self.logger.log
            rewards = self.env.unwrapped.reward_manager
            penalties = {n: g for n, g in PENALTIES.items() if n in rewards.active_terms}
            start = {n: rewards.get_term_cfg(n).weight for n in penalties}

            def grow_penalties(rounds: int) -> None:
                steps = rounds * config.robots * STEPS_PER_ROUND
                for name, goal in penalties.items():
                    scale = penalty_scale(config.goals[goal], steps)
                    rewards.get_term_cfg(name).weight = start[name] * scale

            grow_penalties(self.current_learning_iteration)

            def log_then_check(**numbers) -> None:
                log(**numbers)
                self.count_tries(numbers["it"])
                self.logger.writer.end_round()
                grow_penalties(numbers["it"] + 1)
                if numbers["it"] + 1 < config.rounds and should_pause():
                    self.save()
                    raise Paused

            self.logger.log = log_then_check
            super().learn(*args, **kwargs)

        def begin_as(self, contents: dict) -> None:
            """Start from a brain that can already do something. What it earns must still be learned."""
            policy = self.alg.get_policy()
            state, brain = policy.state_dict(), graft(contents, self.env.senses)
            for i, layer in enumerate(brain["layers"]):
                for part in ("weight", "bias"):
                    if state[f"mlp.{2 * i}.{part}"].shape != layer[part].shape:
                        raise ConfigError("The earlier brain has a network of another size.")
                    state[f"mlp.{2 * i}.{part}"] = layer[part]
            state["obs_normalizer._mean"] = brain["mean"]
            state["obs_normalizer._std"] = brain["spread"] - EPSILON
            state["obs_normalizer._var"] = state["obs_normalizer._std"] ** 2
            state["obs_normalizer.count"] = torch.tensor(SEEN)
            state["distribution.std_param"] = torch.full_like(
                state["distribution.std_param"], CAREFUL
            )
            policy.load_state_dict(state)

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
    from mjlab.utils.torch import configure_torch_backends

    from .labenv import LabEnv
    from .learned import Extras
    from .physics import physics_hash
    from .robots import load_robot
    from .tasks import task_config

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
    robot = load_robot(config.robot)
    extras = Extras(len(robot.motors), config.extras)
    env = LabEnv(ManagerBasedRlEnv(cfg=env_config, device=device), robot, extras)
    runner = None
    try:
        physics = physics_hash(robot.build_model())
        runner = _runner(env, ppo, run, config, physics, device, should_pause)
        if first:
            runner.load(str(saved), map_location=device)
            runner.current_learning_iteration = first
        elif (run / "start.pt").exists():
            what = {"actor": True, "critic": True}
            runner.load(str(run / "start.pt"), load_cfg=what, map_location=device)
            runner.current_learning_iteration = 0
        elif (run / "start_brain.pt").exists():
            runner.begin_as(read_brain(run / "start_brain.pt"))
        elif extras.instinct:  # start as the pure instinct: the first corrections are all zero
            with torch.no_grad():
                last = [m for m in runner.alg.get_policy().modules() if hasattr(m, "weight")][-1]
                last.weight.zero_()
                last.bias.zero_()
        runner.learn(config.rounds - first, init_at_random_ep_len=True)
    finally:
        if runner is not None and runner.logger.writer is not None:
            runner.logger.writer.stop()
        env.close()
