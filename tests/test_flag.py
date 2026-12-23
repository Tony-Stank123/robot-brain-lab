"""Reaching a flag: where it is, how far there still is to go, and what counts as getting there."""

import math

import mujoco
import numpy as np
import pytest
import torch

from robotlab.brains import StandBrain
from robotlab.evaluate import evaluate_flag
from robotlab.flag import REACHED, course_for, steer_to
from robotlab.learned import LearnedBrain, brain_about, graft
from robotlab.programs import Sensor
from robotlab.robots import load_robot
from robotlab.runs import FLAG_SENSES, ConfigError, TrainConfig, new_run
from robotlab.simulation import Simulation, Start
from robotlab.worlds import PRESETS, Object, World, WorldError

OPEN = World(flag=(4.0, 0.0))
WALL = World((Object("wall", 2.0, 0.0, (3.0, 0.1, 0.5), turn=90),), flag=(4.0, 0.0))


def test_a_flag_survives_saving():
    assert World.from_dict(OPEN.to_dict()) == OPEN
    assert World.from_dict({}).flag is None


@pytest.mark.parametrize("flag", [(0.2, 0), (30, 0), (1,), "here", (float("nan"), 2), [None, 1]])
def test_a_flag_must_be_somewhere_sensible(flag):
    with pytest.raises(WorldError):
        World.from_dict({"flag": flag})


def test_the_way_to_go_leads_around_a_wall():
    free, blocked = course_for(OPEN, "unitree_go1"), course_for(WALL, "unitree_go1")
    assert free.reachable and blocked.reachable
    assert free.length == pytest.approx(4.0, abs=0.15)
    assert blocked.length > 4.8
    # Standing right before the wall is further away than standing beside it
    before, beside = blocked.to_go(torch.tensor([[1.7, 0.0], [1.7, 1.8]]))
    assert before > beside


def test_a_flag_that_is_walled_in_is_noticed():
    walls = tuple(
        Object("wall", 4 + x, y, (2.4, 0.1, 0.8), turn=t)
        for x, y, t in ((1, 0, 90), (-1, 0, 90), (0, 1, 0), (0, -1, 0))
    )
    course = course_for(World(walls, flag=(4.0, 0.0)), "unitree_go1")
    assert not course.reachable
    assert math.isfinite(course.length)


def test_a_dog_may_go_under_a_gate_and_up_low_stairs_but_not_up_a_crate():
    def way(thing):
        side = [Object("wall", 2.0, s * 3.0, (4.8, 0.1, 0.8), turn=90) for s in (1, -1)]
        return course_for(World((*side, thing), flag=(4.0, 0.0)), "unitree_go1")

    assert way(Object("gate", 2.0, 0.0)).length < 5
    assert way(Object("box", 2.0, 0.0, (1.2, 1.2, 0.06))).reachable
    assert not way(Object("box", 2.0, 0.0, (1.2, 1.3, 0.4))).reachable


def test_the_map_agrees_with_the_real_shapes():
    """The heights used for finding the way must be those of the world the machine walks in."""
    things = (
        Object("ramp", 1.5, 0.5, (1.2, 0.9, 0.2), turn=30),
        Object("stairs", 3.0, -0.5, turn=-20),
        Object("pillar", 1.0, -1.0),
        Object("box", 4.0, 1.0, (0.5, 0.9, 0.3), turn=45),
    )
    world = World(things, flag=(5.0, 0.0))
    course, sim = (
        course_for(world, "unitree_go1"),
        Simulation("unitree_go1", StandBrain(12), world),
    )
    groups, geom = np.array([1, 0, 0, 0, 0, 0], np.uint8), np.zeros(1, np.int32)
    wrong = 0
    points = np.random.default_rng(0).uniform((-1, -2), (6, 2), (400, 2))
    for x, y in points:
        far = mujoco.mj_ray(
            sim.model, sim.data, np.array([x, y, 3.0]), np.array([0, 0, -1.0]), groups, 1, -1, geom
        )
        wrong += abs((3.0 - far) - course.surface_at(x, y)) > 0.06
    assert wrong < 0.06 * len(points)  # only next to edges, where a cell is part high and part low


def test_starting_places_are_free_and_nearer_than_the_start():
    course = course_for(WALL, "unitree_go1")
    x, y, floor = np.array(course.places).T
    assert len(x) > 50
    assert (np.hypot(x - 4, y) > REACHED).all()
    assert (floor < 0.01).all()
    assert (np.abs(x[np.abs(y) < 1.5] - 2.0) > 0.2).all()


def test_steering_to_the_flag():
    limits = (1.0, 0.5, 1.0)
    ahead = steer_to(torch.tensor([[3.0, 0.0]]), limits)[0]
    behind_left = steer_to(torch.tensor([[-3.0, 0.5]]), limits)[0]
    assert ahead.tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert behind_left[0] < 0.1 and behind_left[2] == pytest.approx(1.0)


@pytest.mark.parametrize("yaw", [0.0, 2.0])
def test_a_sensor_feels_where_the_flag_is(yaw):
    sim = Simulation("unitree_go1", StandBrain(12), World(flag=(3.0, 1.0)))
    sim.reset(Start(yaw=yaw))
    ahead, left = sim.surroundings().flag[0].tolist()
    assert math.hypot(ahead, left) == pytest.approx(math.hypot(3, 1), abs=0.02)
    assert math.atan2(left, ahead) == pytest.approx(
        math.remainder(math.atan2(1, 3) - yaw, 2 * math.pi), abs=0.02
    )
    felt = Sensor("flag", FLAG_SENSES["flag"]).read(sim.surroundings())[0].tolist()
    assert felt[:2] == pytest.approx([ahead / math.hypot(3, 1), left / math.hypot(3, 1)], abs=0.02)


def test_settings_for_reaching_a_flag():
    config = TrainConfig(task="flag", world=OPEN.to_dict())
    assert set(FLAG_SENSES) <= set(config.sensors)
    assert config.needs_beams
    with pytest.raises(ConfigError, match="flag"):
        TrainConfig(task="flag")
    with pytest.raises(ConfigError, match="task"):
        TrainConfig(task="dance")


def test_the_pretrained_brain_can_be_taught_a_new_sense(tmp_path):
    """It must do exactly what it did before, until it learns what the new senses mean."""
    config = TrainConfig(task="flag", world=OPEN.to_dict(), start_from="walker")
    run = new_run(config, tmp_path)
    old = LearnedBrain.load(run / "start_brain.pt")
    robot = load_robot("unitree_go1")
    senses = robot.senses | {"flag": 3, "feelers": 16}
    grown = graft(old._contents, senses)
    inputs = {k: torch.randn(5, n) for k, n in senses.items()}
    new = LearnedBrain(grown | {"extras": {"sensors": FLAG_SENSES}})
    assert torch.allclose(new.act(inputs), old.act(inputs), atol=1e-5)


def test_our_own_sensors_do_not_count_as_strange_code(tmp_path):
    contents = LearnedBrain.load(load_robot("unitree_go1").pretrained_path)._contents
    ours = contents | {"extras": {"sensors": FLAG_SENSES}}
    theirs = contents | {
        "extras": {"sensors": {"flag": FLAG_SENSES["flag"] + "\nprint('hello')\n"}}
    }
    for contents, strange in ((ours, False), (theirs, True)):
        torch.save(contents, tmp_path / "b.pt")
        assert brain_about(tmp_path / "b.pt")["code"] is strange


def test_a_brain_that_only_stands_never_gets_there():
    report = evaluate_flag(StandBrain(12), "unitree_go1", World(flag=(1.5, 0.0)), trials=2)
    assert report.successes == 0
    assert not report.passed
    assert report.seconds is None


def test_the_walker_steered_straight_at_the_flag_gets_there():
    walker = LearnedBrain.load(load_robot("unitree_go1").pretrained_path)
    walker.seeks_flag = True
    report = evaluate_flag(walker, "unitree_go1", World(flag=(2.0, 0.5)), trials=2)
    assert report.successes == 2
    assert 1 < report.seconds < 8


def test_there_is_a_ready_made_course():
    world = PRESETS["flag"]
    for robot in ("unitree_go1", "rover", "drone"):
        course = course_for(world, robot)
        assert course.reachable, robot
        if robot != "drone":  # it simply flies over the walls
            assert course.length > math.hypot(*world.flag) + 0.2  # the straight way is blocked


def test_a_robot_that_got_lost_in_the_numbers_stays_on_the_map():
    course = course_for(World(flag=(3.0, 0.0)), "rover")
    lost = torch.tensor([[math.nan, 0.0], [math.inf, -math.inf], [1e30, 0.0]])
    assert not torch.isnan(course.to_go(lost)).any()
