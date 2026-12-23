"""The app's view of training runs. Uses hand-made run folders; no training happens here."""

import json
import shutil

import pytest

from robotlab.doctor import find_problems
from robotlab.evaluate import evaluate_flag
from robotlab.grade import grade_new
from robotlab.jobs import TrainingJobs
from robotlab.learned import LearnedBrain
from robotlab.runs import TrainConfig, TrainingLock, new_run, set_status
from robotlab.worlds import Object, World

WALKER = "src/robotlab/robots/go1/brains/walker.pt"


@pytest.fixture
def jobs(tmp_path):
    return TrainingJobs(tmp_path)


@pytest.fixture
def run(tmp_path):
    run = new_run(TrainConfig(robots=100, steps=9600), tmp_path)
    rows = [
        {
            "round": i,
            "Train/mean_reward": 10.0 * i,
            "Train/mean_episode_length": 500,
            "Perf/collection_time": 50,
            "Perf/learning_time": 10,
            "Perf/total_fps": 40.0,
        }
        for i in range(3)
    ]
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"rou')
    shutil.copyfile(WALKER, run / "checkpoints" / "step_0000002400.pt")
    return run


def test_detail_uses_steps_minutes_and_plain_names(jobs, run):
    d = jobs.detail(run.name)
    assert d["steps_total"] == 9600 and d["steps_done"] == 7200
    assert d["progress"][1] == {
        "steps": 4800, "minutes": 2.0, "score": 10.0, "upright": 10.0, "reached": None, "seconds": None
    }  # fmt: skip
    assert d["checkpoints"] == [2400]


def test_scores_from_half_finished_tries_are_left_out(jobs, run):
    """Just after continuing, totals are cut short, which looks like a sudden collapse."""
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()[:3]]
    rows[2]["warming_up"] = True
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert [p["score"] for p in jobs.detail(run.name)["progress"]] == [0.0, 10.0, None]


def test_a_run_nobody_is_working_on_is_called_interrupted(jobs, run, tmp_path):
    set_status(run, "running")
    assert jobs.detail(run.name)["state"] == "interrupted"
    with TrainingLock(tmp_path, run.name):
        assert jobs.detail(run.name)["state"] == "running"


def test_can_continue_only_with_a_saved_state(jobs, run):
    set_status(run, "paused")
    assert not jobs.detail(run.name)["can_continue"]
    (run / "resume.pt").write_bytes(b"x")
    assert jobs.detail(run.name)["can_continue"]
    set_status(run, "done")
    assert not jobs.detail(run.name)["can_continue"]


@pytest.mark.parametrize("name", ["..", "../x", "C:/Windows", "", "nope", "a/b"])
def test_run_names_cannot_escape_the_folder(jobs, name):
    with pytest.raises(KeyError):
        jobs.detail(name)
    with pytest.raises(KeyError):
        jobs.brain_file(name, 2400)


def test_brain_file_must_exist(jobs, run):
    assert jobs.brain_file(run.name, 2400).name == "step_0000002400.pt"
    with pytest.raises(KeyError):
        jobs.brain_file(run.name, 1)


def test_a_damaged_run_does_not_hide_the_others(jobs, run, tmp_path):
    (tmp_path / "junk").mkdir()
    (tmp_path / "junk" / "config.json").write_text("{")
    assert [r["id"] for r in jobs.list()] == [run.name, "example-flag", "example-walk"]


def test_starting_is_refused_while_another_run_is_going(jobs, tmp_path):
    with TrainingLock(tmp_path, "other"), pytest.raises(RuntimeError, match="other"):
        jobs.start(TrainConfig())


def test_every_saved_brain_is_graded_once(jobs, run):
    grade_new(run)
    grade_new(run)
    (test,) = jobs.detail(run.name)["tests"]
    assert test["steps"] == 2400 and test["passed"] and test["successes"] == 10
    assert test["speed"] == pytest.approx(0.48, abs=0.03)
    assert jobs.detail(run.name)["first_walk_steps"] == 2400


def test_doctor_explains_a_busy_or_missing_graphics_card():
    assert find_problems("RTX 4050", 5000, 8000) == []
    assert "NVIDIA" in find_problems(None, None, 8000)[0]
    assert "Close games" in find_problems("RTX 4050", 900, 8000)[0]
    assert "memory" in find_problems("RTX 4050", 5000, 900)[0]


def test_the_example_run_is_there_for_everyone(jobs):
    """Someone without an NVIDIA card can still look at a real training run."""
    example = jobs.list()[-1]
    assert example["id"] == "example-walk" and example["example"] is True
    assert example["state"] == "done" and not example["can_continue"]
    d = jobs.detail("example-walk")
    assert d["first_walk_steps"] == 12_386_304 and len(d["tests"]) == 14
    for steps in d["checkpoints"]:
        assert jobs.brain_file("example-walk", steps).exists()
    assert d["newest"] == 30_081_024
    assert jobs.everything("example-walk")["metrics"]["Train/mean_reward"]


def test_a_brain_that_learned_to_reach_a_flag_comes_with_the_app(jobs):
    """So that everyone can place a flag and see it work, whatever their graphics card is."""
    d = jobs.detail("example-flag")
    assert d["example"] and d["task"] == "flag" and d["newest"] == 15_040_512
    results = {t["steps"]: t["successes"] for t in d["tests"]}
    assert [results[s] for s in d["checkpoints"]] == [0, 7, 10]
    brain = LearnedBrain.load(jobs.brain_file("example-flag", d["newest"]))
    away = World((Object("box", 1.5, 0.2), Object("pillar", 2.2, -1.0)), flag=(3.5, -2.0))
    report = evaluate_flag(brain, "unitree_go1", away, trials=3)  # a course it never practised
    assert report.successes == 3


def test_a_run_can_be_deleted_but_the_example_can_not(jobs, run, tmp_path):
    jobs.delete(run.name)
    assert not run.exists() and tmp_path.exists()
    with pytest.raises(RuntimeError):
        jobs.delete("example-walk")
    with pytest.raises(KeyError):
        jobs.delete("..")


def test_a_run_that_is_training_can_not_be_deleted(jobs, run, tmp_path):
    set_status(run, "running")
    with TrainingLock(tmp_path, run.name), pytest.raises(RuntimeError):
        jobs.delete(run.name)
    assert run.exists()


def test_a_flag_run_tells_how_often_and_how_fast_it_gets_there(tmp_path):
    config = TrainConfig(task="flag", world={"flag": [3, 0]}, robots=4096, steps=4096 * 24 * 2)
    run = new_run(config, tmp_path)
    rows = [
        {"round": i, "Perf/collection_time": 1, "Perf/learning_time": 1, "Perf/total_fps": 5}
        | ({"Flag/reached": 0.25, "Flag/seconds": 6.0} if i else {})
        for i in range(2)
    ]
    (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
    found = TrainingJobs(tmp_path).detail(run.name)
    assert found["task"] == "flag" and found["flag"] == [3.0, 0.0]
    assert [(p["reached"], p["seconds"]) for p in found["progress"]] == [(None, None), (0.25, 6.0)]
