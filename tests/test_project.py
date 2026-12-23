import dataclasses
import importlib.util
import json
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from robotlab.jobs import EXAMPLES
from robotlab.project import code_files, learning_chart, make_project, needs_the_app, training_code
from robotlab.robots import load_robot
from robotlab.runs import TrainConfig

LEVEL = "import torch\n\nWEIGHT = 0.5\n\n\ndef reward(world):\n    return torch.exp(-world.gravity[:, :2].square().sum(dim=1) / 0.05)\n"


def imported(text: str, folder: Path):
    (folder / "own_1.py").write_text(LEVEL, encoding="utf8")
    (folder / "train.py").write_text(text, encoding="utf8")
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location("exported_train", folder / "train.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(folder))
        sys.modules.pop("own_1", None)


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"goals": {"obey": 2, "smooth": 0.5, "high_steps": 0, "pushes": 0.25}, "seed": 4},
        {"real_senses": True, "robots": 512, "steps": 5_000_000},
        {"expert": {"ppo.algorithm.gamma": 0.98, "task.rewards.action_rate_l2.weight": -0.2}},
        {"goals": {"smooth": 3, "high_steps": 2}},
        {"rewards": {"stay level": LEVEL}},
    ],
)
def test_the_script_trains_with_exactly_the_same_settings(changes, tmp_path):
    from robotlab.tasks import task_config

    config = TrainConfig(**changes)
    assert not needs_the_app(config)
    env, ppo = imported(training_code(config), tmp_path).settings()
    wanted_env, wanted_ppo = task_config(config)
    assert dataclasses.asdict(ppo) == dataclasses.asdict(wanted_ppo)
    growing = env.curriculum.pop("grow_penalties", None)
    assert bool(growing) == (max(config.goals["smooth"], config.goals["high_steps"]) > 1)
    if config.rewards:  # the same reward, reached another way
        mine, app = env.rewards.pop("own_stay_level"), wanted_env.rewards.pop("own_stay_level")
        assert mine.weight == app.weight == 0.5
    assert repr(env) == repr(wanted_env)


@pytest.mark.parametrize(
    "changes", [{"robot": "rover"}, {"rhythm": 3.0}, {"injury": "any"}, {"memory": 2}]
)
def test_when_it_needs_the_app_it_says_so(changes):
    config = TrainConfig(**changes)
    text = training_code(config)
    assert needs_the_app(config) in text
    compile(text, "train.py", "exec")
    (name,) = changes
    assert f"{name}={changes[name]!r}" in text


@pytest.mark.parametrize("robot", ["unitree_go1", "rover", "drone"])
def test_a_project_works_and_describes_itself(robot, tmp_path):
    out = tmp_path / "a.zip"
    checked = make_project(load_robot(robot).pretrained_path, robot, out, "My first <robot>", b"jpg", {"score": 44})  # fmt: skip
    assert checked["stayed_up"] and abs(checked["speed"] - 0.5) < 0.1
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        readme = z.read("my-first--robot/README.md").decode()
    folder = "my-first--robot/"
    for file in ("README.md", "watch.py", "brain.py", "policy.npz", "requirements.txt", "robot/robot.xml", "picture.jpg", "results/torture-test.json"):  # fmt: skip
        assert folder + file in names
    assert "44 of 100" in readme and "My first &lt;robot&gt;" in readme
    assert "Nothing was tried on a real robot" in readme
    if robot == "unitree_go1":
        assert folder + "robot/LICENSE" in names


def test_a_block_brain_shows_its_own_code_first():
    files = code_files("configs/Trot.json", "unitree_go1")
    assert [f["name"] for f in files] == ["instinct.py", "brain.py", "watch.py"]
    assert "def act_all" in files[0]["text"]


def test_nothing_personal_is_in_a_project(tmp_path):
    out = tmp_path / "a.zip"
    make_project("configs/Trot.json", "unitree_go1", out)
    home = Path.home().name.lower().encode()
    with zipfile.ZipFile(out) as z:
        for name in z.namelist():
            assert home not in z.read(name).lower(), name


def test_the_chart_is_a_picture_of_the_tests():
    tests = [{"steps": s, "speed": v, "passed": v > 0.35} for s, v in ((1e6, 0.0), (2e6, 0.4))]
    picture = ET.fromstring(learning_chart(tests))
    dots = [e for e in picture.iter() if e.tag.endswith("circle")]
    assert len(dots) == 2 and json.dumps(dots[1].attrib)
    assert dots[0].attrib["fill"] == "#ffffff" != dots[1].attrib["fill"]


def test_a_brain_that_came_with_the_app_is_not_passed_off_as_yours(tmp_path):
    def readme(brain: Path) -> str:
        make_project(brain, "unitree_go1", tmp_path / "a.zip")
        with zipfile.ZipFile(tmp_path / "a.zip") as z:
            return z.read("my-robot-brain/README.md").decode()

    shutil.copytree(EXAMPLES / "example-walk", tmp_path / "mine")
    brain = max((EXAMPLES / "example-walk/checkpoints").glob("*.pt"))
    words = "came with Robot Brain Lab"
    assert words in readme(brain)
    assert words in readme(load_robot("unitree_go1").pretrained_path)
    assert words not in readme(tmp_path / "mine/checkpoints" / brain.name)


def test_a_project_with_a_flag_brain_tells_how_it_reaches_the_flag(tmp_path):
    from test_server import FLAG_WORLD, flag_brain

    run = tmp_path / "runs/2026-01-01_120000_flag_s0"
    run.mkdir(parents=True)
    flag_brain(run / "brain.pt")
    config = TrainConfig(task="flag", world=FLAG_WORLD)
    (run / "config.json").write_text(json.dumps(dataclasses.asdict(config)))
    (run / "metrics.jsonl").write_text('{"round": 0}\n')
    row = {"suite": "reach-flag@1", "trials": 10, "falls": 0, "problems": []}
    rows = [row | {"steps": 1e6, "successes": 0, "seconds": None, "passed": False}]
    rows += [row | {"steps": 2e6, "successes": 10, "seconds": 3.06, "passed": True}]
    (run / "tests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    checked = make_project(run / "brain.pt", "unitree_go1", tmp_path / "a.zip")
    assert 3 < checked["reached"] < 15 and checked["stayed_up"]
    with zipfile.ZipFile(tmp_path / "a.zip") as z:
        readme = z.read("my-robot-brain/README.md").decode()
        chart = z.read("my-robot-brain/results/learning.svg").decode()
    assert "10 of 10" in readme and "3.1 seconds" in readme and "flag" in readme
    assert "asked for 0.5" not in readme and "0.5 m/s" not in chart
    assert "looks for a flag" in readme  # why its training needs the app
