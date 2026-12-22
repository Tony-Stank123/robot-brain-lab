import json

import pytest

from robotlab.runs import ConfigError, MetricsFile, TrainConfig, new_run


def write(tmp_path, text):
    path = tmp_path / "c.toml"
    path.write_text(text, encoding="utf8")
    return path


def test_shipped_config_loads():
    c = TrainConfig.load("configs/walk.toml")
    assert (c.name, c.robot, c.seed) == ("walk", "unitree_go1", 0)


@pytest.mark.parametrize(
    "text,word",
    [
        ("robts = 5", "robts"),
        ("robots = 0", "robots"),
        ("robots = 'many'", "robots"),
        ("steps = 10", "steps"),
        ("robot = 'cat'", "cat"),
        ("name = '../evil'", "name"),
        ("robots = ", "read"),
    ],
)
def test_mistakes_are_explained(tmp_path, text, word):
    with pytest.raises(ConfigError, match=word):
        TrainConfig.load(write(tmp_path, text))


def test_steps_are_rounded_up_to_whole_rounds():
    c = TrainConfig(robots=1000, steps=1_000_000)
    assert c.rounds == 42  # 1000 robots x 24 steps = 24,000 per round


def test_run_folder_records_what_is_needed_to_repeat_it(tmp_path):
    run = new_run(TrainConfig(seed=3), tmp_path)
    assert TrainConfig(**json.loads((run / "config.json").read_text())).seed == 3
    m = json.loads((run / "manifest.json").read_text())
    assert {"commit", "uncommitted_changes", "packages", "physics", "started", "gpu"} <= m.keys()
    assert m["packages"]["mjlab"]
    assert json.loads((run / "status.json").read_text())["state"] == "running"


def test_two_runs_never_share_a_folder(tmp_path):
    assert new_run(TrainConfig(), tmp_path) != new_run(TrainConfig(), tmp_path)


def test_metrics_are_one_row_per_round(tmp_path):
    f = MetricsFile(tmp_path / "m.jsonl")
    f.add("a", 1.0, 0)
    f.add("b", 2.0, 0)
    f.add("a", 3.0, 1)
    f.close()
    rows = [json.loads(line) for line in (tmp_path / "m.jsonl").read_text().splitlines()]
    assert rows == [{"round": 0, "a": 1.0, "b": 2.0}, {"round": 1, "a": 3.0}]


def test_bad_numbers_stay_valid_json(tmp_path):
    f = MetricsFile(tmp_path / "m.jsonl")
    f.add("a", float("nan"), 0)
    f.close()
    assert json.loads((tmp_path / "m.jsonl").read_text()) == {"round": 0, "a": None}
