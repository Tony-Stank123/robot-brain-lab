"""Brains and sensors written by the user."""

import pytest
import torch

from robotlab.programs import CodeBrain, ProgramError, Sensor, check_brain, check_sensor
from robotlab.robots import load_robot
from robotlab.simulation import Simulation

SIZES = load_robot("rover").senses
SIMPLE = """
def act(senses, memory):
    memory["count"] = memory.get("count", 0) + 1
    speed = senses["command"][0]
    return [speed, speed, speed, memory["count"]]
"""
FOR_ALL = """
def init_memory(n, device):
    return {"count": torch.zeros(n, device=device)}

def act_all(senses, memory):
    memory["count"] = memory["count"] + 1
    return memory["count"][:, None] + 0 * senses["command"][:, :1].expand(-1, 4)
"""


def test_a_simple_brain_drives_and_remembers():
    sim = Simulation("rover", CodeBrain(SIMPLE, 4))
    sim.command = (0.5, 0, 0)
    sim.step()
    sim.step()
    assert sim._last_action.tolist() == [0.5, 0.5, 0.5, 2.0]


def test_reset_only_forgets_the_robots_that_restarted():
    senses = {"command": torch.zeros(3, 3), "gravity": torch.zeros(3, 3)}
    for text in (FOR_ALL, SIMPLE):
        brain = CodeBrain(text, 4)
        for _ in range(3):
            brain.act(senses)
        brain.reset(torch.tensor([1]))
        assert brain.act(senses)[:, 3].tolist() == [4, 1, 4]


@pytest.mark.parametrize(
    "text, words",
    [
        ("def act(senses, memory):\n    return [1, 2", "Line 2"),
        ("x = 1", "def act"),
        ("def act(senses, memory):\n    a = 1\n    return senses['nose']", "Line 3.*nose"),
        ("def act(senses, memory):\n    return [1]", "4 numbers"),
        ("def act(senses, memory):\n    return [float('nan')] * 4", "finite"),
    ],
)
def test_mistakes_are_explained_with_a_line_number(text, words):
    with pytest.raises(ProgramError, match=words):
        check_brain(CodeBrain(text, 4), SIZES)


def test_instincts_must_work_for_many_robots_at_once():
    check_brain(CodeBrain(FOR_ALL, 4), SIZES, training=True)
    with pytest.raises(ProgramError, match="one robot at a time"):
        check_brain(CodeBrain(SIMPLE, 4), SIZES, training=True)
    mixed = "def act_all(senses, memory):\n    return senses['gravity'].mean().expand(len(senses['gravity']), 4)"
    with pytest.raises(ProgramError, match="mixes robots up"):
        check_brain(CodeBrain(mixed, 4), SIZES, training=True)
    forgetful = FOR_ALL.replace("init_memory", "something_else").replace(
        'memory["count"] = memory["count"] + 1',
        'memory["count"] = memory.get("count", torch.zeros(len(senses["gravity"]))) + 1',
    )
    with pytest.raises(ProgramError, match="still remembers"):
        check_brain(CodeBrain(forgetful, 4), SIZES, training=True)


def test_example_sensors_work_and_wrong_ones_are_explained():
    from robotlab.designs import sensor_names, sensor_text

    assert {"radar", "feet"} <= set(sensor_names())
    for name in sensor_names():
        check_sensor(Sensor(name, sensor_text(name)), 12, 4)
    with pytest.raises(ProgramError, match="NAMES"):
        Sensor("x", "def read(world):\n    return world.gravity")
    wrong = Sensor("x", "NAMES = ['a']\ndef read(world):\n    return world.gravity")
    with pytest.raises(ProgramError, match=r"\(8, 1\)"):
        check_sensor(wrong, 12, 4)


def test_a_sensor_reaches_the_brain():
    from robotlab.designs import sensor_text
    from robotlab.worlds import Object, World

    text = "def act(senses, memory):\n    return senses['radar'] + [0]"
    brain = CodeBrain(text, 4, sensors=[Sensor("radar", sensor_text("radar"))])
    sim = Simulation("rover", brain, World((Object("wall", 2.0, 0, turn=90),)))
    sim.step()
    ahead, left, right, _ = sim._last_action
    assert ahead == pytest.approx((2 - 0.04) / 4, abs=0.02) and left == right == 1
