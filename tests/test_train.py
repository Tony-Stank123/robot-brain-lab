"""A tiny real training run, on the processor so that it works without a graphics card."""

import json

import pytest

from robotlab.learned import LearnedBrain
from robotlab.runs import TrainConfig, new_run

pytest.importorskip("mjlab")


def test_training_settings_match_what_the_brain_file_assumes():
    """If mjlab reorders the senses, a trained brain would silently get scrambled input."""
    from robotlab.train import task_config

    env, ppo = task_config(TrainConfig(robots=8, seed=7))
    assert list(env.observations["actor"].terms) == [
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "actions",
        "command",
    ]
    assert all(
        t.scale is None and not t.history_length for t in env.observations["actor"].terms.values()
    )
    assert env.scene.num_envs == 8 and env.seed == 7 and ppo.seed == 7
    assert ppo.clip_actions is None and ppo.actor.obs_normalization


def test_goals_change_the_task_and_defaults_leave_it_alone():
    from robotlab.train import task_config

    plain, _ = task_config(TrainConfig())
    assert plain.rewards["track_linear_velocity"].weight == 2.0
    assert plain.rewards["action_rate_l2"].weight == -0.1
    assert plain.rewards["foot_clearance"].weight == -2.0
    assert plain.events["push_robot"].params["velocity_range"]["x"] == (-0.5, 0.5)
    goals = {"obey": 0.5, "smooth": 3, "high_steps": 2, "pushes": 0}
    env, _ = task_config(TrainConfig(goals=goals))
    assert env.rewards["track_linear_velocity"].weight == 1.0
    assert env.rewards["track_angular_velocity"].weight == 1.0
    assert env.rewards["action_rate_l2"].weight == -0.1  # the rest is added later
    assert env.rewards["foot_clearance"].weight == -2.0
    assert env.events["push_robot"].params["velocity_range"]["x"] == (0, 0)


def test_short_run_leaves_a_usable_brain_and_record(tmp_path):
    from robotlab.train import train

    run = train(
        TrainConfig(robots=8, steps=8 * 24 * 3, save_every=2), tmp_path, device="cpu", grade=False
    )
    assert json.loads((run / "status.json").read_text())["state"] == "done"
    assert len((run / "metrics.jsonl").read_text().splitlines()) == 3
    brain = LearnedBrain.load(run / "brain.pt")
    assert brain.info["steps"] == 8 * 24 * 3 and brain.info["physics"]
    assert len(list((run / "checkpoints").iterdir())) >= 2


def test_pause_saves_and_continue_finishes(tmp_path):
    from robotlab.train import run_training

    run = new_run(TrainConfig(robots=8, steps=8 * 24 * 4, save_every=50), tmp_path)
    asked = iter([False, True])
    run_training(run, "cpu", should_pause=lambda: next(asked), grade=False)
    assert json.loads((run / "status.json").read_text())["state"] == "paused"
    assert LearnedBrain.load(run / "brain.pt").info["steps"] == 8 * 24 * 2
    run_training(run, "cpu", grade=False)
    assert json.loads((run / "status.json").read_text())["state"] == "done"
    rounds = [
        json.loads(line)["round"] for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    assert rounds == [0, 1, 2, 3]
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r.get("warming_up", False) for r in rows] == [False, False, True, True]
    assert LearnedBrain.load(run / "brain.pt").info["steps"] == 8 * 24 * 4


def test_closing_the_app_saves_the_run_it_is_training(tmp_path):
    import time

    from robotlab.jobs import TrainingJobs

    jobs = TrainingJobs(tmp_path, device="cpu")
    name = jobs.start(TrainConfig(robots=8, steps=8 * 24 * 100_000, save_every=100_000))
    with pytest.raises(RuntimeError, match=name):
        jobs.start(TrainConfig())
    end = time.monotonic() + 90
    while len(jobs.detail(name)["progress"]) < 2:
        assert time.monotonic() < end, jobs.detail(name)
        time.sleep(0.2)
    jobs.close()
    d = TrainingJobs(tmp_path).detail(name)
    assert d["state"] == "paused" and d["can_continue"]
    assert d["newest"] == d["steps_done"]


def test_strong_penalties_wait_until_it_can_walk():
    from robotlab.train import penalty_scale

    million = 1_000_000
    assert [penalty_scale(3, m * million) for m in (0, 12, 16, 20, 40)] == [1, 1, 2, 3, 3]
    assert penalty_scale(0.5, 40 * million) == 1  # weaker penalties are weaker from the start
