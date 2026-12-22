"""A tiny real training run, on the processor so that it works without a graphics card."""

import json

import pytest

from robotlab.learned import LearnedBrain
from robotlab.runs import TrainConfig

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


def test_short_run_leaves_a_usable_brain_and_record(tmp_path):
    from robotlab.train import train

    run = train(TrainConfig(robots=8, steps=8 * 24 * 3, save_every=2), tmp_path, device="cpu")
    assert json.loads((run / "status.json").read_text())["state"] == "done"
    assert len((run / "metrics.jsonl").read_text().splitlines()) == 3
    brain = LearnedBrain.load(run / "brain.pt")
    assert brain.info["steps"] == 8 * 24 * 3 and brain.info["physics"]
    assert len(list((run / "checkpoints").iterdir())) >= 2
