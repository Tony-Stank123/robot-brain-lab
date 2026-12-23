"""The documented Python API, and the examples in docs/LAB.md."""

import re
import tomllib
from pathlib import Path

from robotlab import api
from robotlab.runs import TrainConfig, filled_in
from robotlab.tasks import expert_settings

GUIDE = Path("docs/LAB.md").read_text(encoding="utf8")


def blocks(kind: str) -> list[str]:
    return re.findall(rf"```{kind}\n(.*?)```", GUIDE, re.DOTALL)


def test_everything_promised_exists():
    assert all(hasattr(api, name) for name in api.__all__)


def test_the_python_examples_in_the_guide_only_use_the_api():
    examples = blocks("python")
    assert len(examples) >= 4
    for text in examples:
        compile(text, "docs/LAB.md", "exec")
        for name in re.findall(r"\brl\.(\w+)", text):
            assert name in api.__all__, name


def test_the_settings_in_the_guide_are_accepted(tmp_path):
    seen = 0
    for text in blocks("toml"):
        d = tomllib.loads(text)
        if "methods" in d:
            file = tmp_path / "study.toml"
            file.write_text(text, encoding="utf8")
            study = api.Study.load(file)
            assert len(study.seeds) == 5
        elif "robots" in d:
            settings = TrainConfig(**filled_in(d, Path("configs")))
            assert (
                settings.expert and settings.expert.keys() <= expert_settings("unitree_go1").keys()
            )
        else:
            continue
        seen += 1
    assert seen >= 2


def test_the_commands_in_the_guide_exist():
    import subprocess
    import sys

    said = subprocess.run(
        [sys.executable, "-m", "robotlab.cli", "--help"], capture_output=True, text=True, check=True
    ).stdout
    for text in blocks("powershell"):
        for command in re.findall(r"^robotlab (\w+)", text, re.MULTILINE):
            assert command in said


def test_a_brain_can_be_watched_and_judged_from_python():
    brain = api.open_brain("src/robotlab/robots/rover/brains/walker.pt", "rover")
    world = api.World((api.Object("box", 3.0, 0.0),))
    sim = api.Simulation("rover", brain, world)
    sim.command = (0.5, 0.0, 0.0)
    for _ in range(50):
        sim.step()
    assert not sim.status().fallen
    assert api.evaluate(brain, "rover").passed
