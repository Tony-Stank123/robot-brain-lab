"""The app's view of training runs. Uses hand-made run folders; no training happens here."""

import json
import shutil

import pytest

from robotlab.doctor import find_problems
from robotlab.grade import grade_new
from robotlab.jobs import TrainingJobs
from robotlab.runs import TrainConfig, TrainingLock, new_run, set_status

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
    assert d["progress"][1] == {"steps": 4800, "minutes": 2.0, "score": 10.0, "upright": 10.0}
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
    assert [r["id"] for r in jobs.list()] == [run.name]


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
