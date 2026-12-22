import shutil

import numpy as np
import pytest
import torch

from robotlab.brains import RestBrain
from robotlab.robots import MachineError, load_folder, load_robot, robot_names
from robotlab.robots import folder as folder_module
from robotlab.simulation import Simulation

SHIPPED = ["unitree_go1", "drone", "rover"]


class Fixed:
    def __init__(self, action):
        self.action = torch.tensor([action], dtype=torch.float32)

    def reset(self, env_ids=None):
        pass

    def act(self, obs):
        return self.action


def drive(name, action, steps=50):
    sim = Simulation(name, Fixed(action))
    for _ in range(steps):
        sim.step()
    return sim


def test_the_shipped_machines_are_listed():
    assert robot_names()[:3] == SHIPPED


@pytest.mark.parametrize("name", SHIPPED)
def test_every_machine_gives_the_senses_it_promises(name):
    sim = Simulation(name, RestBrain(len(load_robot(name).motors)))
    for _ in range(5):
        sim.step()
    assert {k: v.shape[1] for k, v in sim.observe().items()} == sim.robot.senses


def test_the_drone_hovers_at_rest():
    sim = drive("drone", [0, 0, 0, 0])
    assert sim.status().height == pytest.approx(1.0, abs=0.02) and not sim.status().fallen


def test_drone_rotors_push_and_turn_the_right_way():
    assert drive("drone", [0.2] * 4, 20).status().height > 1.02
    left = drive("drone", [0.1, -0.1, 0.1, -0.1], 5)  # more push on the right side
    assert left.data.qvel[3] < 0  # rolls to the left
    ccw = drive("drone", [0.3, -0.3, -0.3, 0.3], 10)
    assert ccw.data.qvel[5] > 0.05


def test_a_drone_that_hits_the_floor_has_crashed():
    assert drive("drone", [-1] * 4, 60).status().fallen


def test_the_rover_drives_and_turns():
    ahead = drive("rover", [1, 1, 1, 1], 100)
    assert ahead.body_velocity()[0] == pytest.approx(0.4, abs=0.08)
    assert all(ahead.status().feet_down)
    left = drive("rover", [2, -2, 2, -2], 100)  # right wheels forward, left wheels back
    assert left.data.qvel[5] > 0.3


@pytest.fixture
def copy(tmp_path):
    shutil.copytree(folder_module.Path(folder_module.__file__).parent / "rover", tmp_path / "mine")
    return tmp_path / "mine"


def test_your_own_folder_works(copy, monkeypatch):
    monkeypatch.setattr("robotlab.robots.YOURS", copy.parent)
    assert "mine" in robot_names()
    assert Simulation("mine", RestBrain(4)).robot.name == "Rover"


@pytest.mark.parametrize(
    "old, new, message",
    [
        ('kind = "wheels"', 'kind = "magic"', "legs, wheels or rotors"),
        ('body = "body"', 'body = "torso"', "no body called"),
        ('"wheel_RL"]\noffset', '"wheel_XX"]\noffset', "motor order"),
        ("scale = 5.0", "scale = [1, 2]", "4 numbers"),
        ('= "tyre_FR"', '= "tyre_XX"', "don't exist"),
        ("height = 0.12", "", "'height'"),
        ("name =", "name", "can't be read"),
        ('"rover.xml"', '"../../secret.xml"', "inside the machine's folder"),
    ],
)
def test_mistakes_in_a_machine_are_explained(copy, old, new, message):
    file = copy / "machine.toml"
    text = file.read_text(encoding="utf8")
    assert old in text
    file.write_text(text.replace(old, new, 1), encoding="utf8")
    with pytest.raises(MachineError, match=message):
        load_folder(copy)


def test_limp_motors_work_on_every_machine():
    for name in SHIPPED:
        sim = Simulation(name, RestBrain(len(load_robot(name).motors)))
        limb = next(iter(sim.robot.limbs))
        sim.set_strength(limb, 0)
        sim.step()
        ids = [sim._actuator_of[m] for m in sim.robot.limbs[limb]]
        assert np.all(sim.data.actuator_force[ids] == 0)
