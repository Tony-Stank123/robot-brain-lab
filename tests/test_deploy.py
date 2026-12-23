"""The exported controller must do exactly what the brain does here, and stop when it should."""

import json
import zipfile

import numpy as np
import pytest
import torch

from robotlab.deploy import SimulatedRobot, deploy, load_script, motors_of, onnx_model
from robotlab.learned import LearnedBrain, read_brain
from robotlab.robots import load_robot
from robotlab.simulation import Simulation
from robotlab.worlds import EMPTY, World


def unpack(path, robot, tmp_path):
    about = deploy(path, robot, tmp_path / "pack.zip")
    with zipfile.ZipFile(tmp_path / "pack.zip") as z:
        z.extractall(tmp_path)
    return about, next(p for p in tmp_path.iterdir() if p.is_dir())


def assert_same_commands(folder, brain, robot, steps=60, world=EMPTY):
    """Feed the exported controller and our own brain the same moments."""
    controller = load_script(folder).Brain(folder)
    sim, machine = Simulation(robot, brain, world), SimulatedRobot(robot)
    sim.reset()
    sim.command = (0.4, 0.0, 0.1)
    machine.sim = sim
    controller.reset()
    for _ in range(steps):
        ours = controller.decide(machine.read(), sim.command, sim.target_height)
        sim.step()
        theirs = sim.robot.action_to_targets(sim._last_action)
        np.testing.assert_allclose(
            ours, np.clip(theirs, controller.low, controller.high), atol=1e-4
        )


@pytest.mark.parametrize("robot", ["unitree_go1", "drone", "rover"])
def test_the_pack_drives_the_simulated_machine(robot, tmp_path):
    path = load_robot(robot).pretrained_path
    about, folder = unpack(path, robot, tmp_path)
    assert about["checked_in_simulation"]["worked"], about["checked_in_simulation"]
    assert_same_commands(folder, LearnedBrain.load(path), robot)
    assert "only ever been tried in a simulator" in (folder / "README.md").read_text("utf8")
    data = np.load(folder / "experience.npz")
    assert len(data["action"]) == about["experience_rows"] and not data["fallen"].any()


def test_a_block_brain_can_be_exported_too(tmp_path):
    from robotlab.blocks import starter
    from robotlab.designs import checked_design, design_brain, save_design

    made = {"name": "Mine", "robot": "rover", "kind": "blocks", "blocks": starter("rover")}
    design = checked_design(made | {"sensors": {}})
    save_design(design, tmp_path)
    about, folder = unpack(tmp_path / "Mine.json", "rover", tmp_path)
    assert about["checked_in_simulation"]["worked"] and not about["network"]
    assert_same_commands(folder, design_brain(design), "rover")


def test_a_hybrid_with_a_sensor_and_a_clock_matches(tmp_path):
    from robotlab.blocks import compile_blocks, starter
    from robotlab.designs import sensor_text

    made = torch.Generator().manual_seed(0)
    base = load_robot("rover").senses
    memory = {"moments": 2, "senses": dict(base)}
    more = {"memory": 2 * sum(base.values()), "radar": 3, "rhythm": 2, "instinct": 4}
    senses = base | more
    n = sum(senses.values())
    code = compile_blocks(starter("rover"), "rover")
    contents = {
        "format": "robotlab/brain", "format_version": 1, "activation": "elu", "info": {"robot": "rover"},
        "senses": senses,
        "extras": {"memory": memory, "rhythm": 2.0, "scale": 0.3, "sensors": {"radar": sensor_text("radar")},
                   "instinct": {"name": "x", "code": code, "sensors": {}}},
        "mean": torch.zeros(1, n), "spread": torch.ones(1, n),
        "layers": [{"weight": torch.randn(8, n, generator=made) / 5, "bias": torch.zeros(8)},
                   {"weight": torch.randn(4, 8, generator=made) / 5, "bias": torch.zeros(4)}],
    }  # fmt: skip
    torch.save(contents, tmp_path / "h.pt")
    _, folder = unpack(tmp_path / "h.pt", "rover", tmp_path)
    assert_same_commands(folder, LearnedBrain.load(tmp_path / "h.pt"), "rover")


def test_onnx_gives_the_same_answers():
    from onnx.reference import ReferenceEvaluator

    path = load_robot("unitree_go1").pretrained_path
    brain, contents = LearnedBrain.load(path), read_brain(path)
    x = torch.randn(7, contents["mean"].shape[1])
    ours = brain._network((x - brain._mean) / brain._spread).numpy()
    theirs = ReferenceEvaluator(onnx_model(contents)).run(None, {"senses": x.numpy()})[0]
    np.testing.assert_allclose(ours, theirs, atol=1e-4)


def test_motor_numbers_come_from_the_physics():
    hip = motors_of(load_robot("unitree_go1"))[0]
    assert hip["command"] == "angle" and hip["most_effort"] == 23.7 and hip["stiffness"] > 0
    assert {m["command"] for m in motors_of(load_robot("drone"))} == {"force"}
    assert {m["command"] for m in motors_of(load_robot("rover"))} == {"speed"}


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    path = load_robot("rover").pretrained_path
    return unpack(path, "rover", tmp_path_factory.mktemp("pack"))[1]


@pytest.mark.parametrize(
    "change, words",
    [
        ({"gravity": np.array([1.0, 0, -0.2])}, "leans"),
        ({"age": 0.5}, "old"),
        ({"joint_speeds": np.full(4, np.nan)}, "finite"),
    ],
)
def test_it_stops_when_something_is_wrong(pack, change, words):
    controller, machine = load_script(pack), SimulatedRobot("rover")
    read = machine.read
    machine.read = lambda: read() | (change if machine.time > 4 else {})
    why = controller.run(machine, controller.Brain(pack), (0.5, 0, 0), 5, clock=machine)
    assert words in why and machine.stopped and machine.time < 5


def test_the_stop_button_works_and_orders_are_limited(pack):
    controller, machine = load_script(pack), SimulatedRobot("rover")
    machine.stop_pressed = lambda: machine.time > 4
    asked = []
    brain = controller.Brain(pack)
    decide = brain.decide
    brain.decide = lambda m, command, h: asked.append(command) or decide(m, command, h)
    assert "button" in controller.run(machine, brain, (50, 0, 0), 5, clock=machine)
    limits = json.loads((pack / "deploy.json").read_text("utf8"))["safety"]["command_limits"]
    assert machine.stopped and max(c[0] for c in asked) <= limits[0]


def test_training_data_is_in_the_pack(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.jsonl").write_text('{"round": 0, "a": 1}\n{"round": 1, "a": 2, "b": 3}\n')
    (run / "brain.pt").write_bytes(load_robot("rover").pretrained_path.read_bytes())
    about, folder = unpack(run / "brain.pt", "rover", tmp_path / "out")
    assert about["has_training_data"]
    assert (folder / "training.csv").read_text().splitlines() == ["round,a,b", "0,1,", "1,2,3"]


def test_the_controller_needs_no_disk_while_it_drives(tmp_path):
    """A real robot can't wait 50 times a second for a file."""
    _, folder = unpack(load_robot("rover").pretrained_path, "rover", tmp_path)
    controller = load_script(folder).Brain(folder)
    (folder / "policy.npz").unlink()
    machine = SimulatedRobot("rover")
    assert len(controller.decide(machine.read(), (0.4, 0.0, 0.0))) == len(controller.offset)


def test_a_flag_brain_finds_its_own_way_and_stops_there(tmp_path):
    from test_server import flag_brain

    flag_brain(tmp_path / "f.pt")
    about, folder = unpack(tmp_path / "f.pt", "unitree_go1", tmp_path)
    checked = about["checked_in_simulation"]
    assert checked["worked"] and set(checked["ended"]) == {"It reached the flag."}
    assert_same_commands(
        folder, LearnedBrain.load(tmp_path / "f.pt"), "unitree_go1", world=World(flag=(2.0, 1.5))
    )
    readme = (folder / "README.md").read_text("utf8")
    assert "`flag`" in readme and "when asked for" not in readme
    senses = np.load(folder / "experience.npz")["flag"]
    assert len(np.unique(senses[:, 2].round(1))) > 3  # it saw flags near and far


def untrained(robot, path):
    """Random numbers in place of a trained brain. Good enough to compare two ways to run it."""
    made, machine = torch.Generator().manual_seed(0), load_robot(robot)
    n, motors = sum(machine.senses.values()), len(machine.motors)
    contents = {
        "format": "robotlab/brain", "format_version": 1, "activation": "elu", "info": {"robot": robot},
        "senses": dict(machine.senses), "mean": torch.zeros(1, n), "spread": torch.ones(1, n),
        "layers": [{"weight": torch.randn(8, n, generator=made) / 5, "bias": torch.zeros(8)},
                   {"weight": torch.randn(motors, 8, generator=made) / 5, "bias": torch.zeros(motors)}],
    }  # fmt: skip
    torch.save(contents, path)
    return path


@pytest.mark.parametrize("name", ["car", "crawler", "copter"])
def test_a_machine_from_a_file_can_be_exported(name, tmp_path, monkeypatch):
    import test_importer

    from robotlab.importer import bring_in
    from robotlab.project import make_project

    monkeypatch.setattr("robotlab.robots.YOURS", tmp_path / "machines")
    bring_in({"robot.urdf": getattr(test_importer, name)()}, tmp_path / "machines", name=name)
    path = untrained(name, tmp_path / "b.pt")
    (tmp_path / "out").mkdir()
    _, folder = unpack(path, name, tmp_path / "out")
    assert_same_commands(folder, LearnedBrain.load(path), name)
    make_project(path, name, tmp_path / "p.zip")
    with zipfile.ZipFile(tmp_path / "p.zip") as z:
        assert "my-robot-brain/robot/robot.xml" in z.namelist()
