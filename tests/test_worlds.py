import numpy as np
import pytest

from robotlab.brains import StandBrain
from robotlab.physics import physics_hash
from robotlab.robots import load_robot
from robotlab.simulation import BEAM_RANGE, Simulation
from robotlab.worlds import EMPTY, KINDS, PRESETS, Object, World, WorldError


def stand(world=EMPTY, seconds=1.0):
    sim = Simulation("unitree_go1", StandBrain(12), world)
    for _ in range(round(seconds * 50)):
        sim.step()
    return sim


def test_an_empty_world_is_exactly_the_training_physics():
    robot = load_robot("unitree_go1")
    assert physics_hash(robot.build_model(World())) == physics_hash(robot.build_model())
    assert physics_hash(Simulation("unitree_go1", StandBrain(12)).model) == physics_hash(
        robot.build_model()
    )


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_of_object_can_be_built(kind):
    sim = Simulation("unitree_go1", StandBrain(12), World((Object(kind, 3, 0),)))
    sim.step()
    assert not sim.status().fallen


@pytest.mark.parametrize("name", PRESETS)
def test_presets_survive_saving_and_loading(name, tmp_path):
    import json

    (tmp_path / "w.json").write_text(json.dumps(PRESETS[name].to_dict()))
    assert World.load(tmp_path / "w.json") == PRESETS[name]


@pytest.mark.parametrize(
    "bad",
    [
        {"objects": [{"kind": "dragon", "x": 0, "y": 0}]},
        {"objects": [{"kind": "box", "x": float("nan"), "y": 0}]},
        {"objects": [{"kind": "box", "x": 0, "y": 0, "size": [1]}]},
        {"objects": [{"kind": "wall", "x": 0, "y": 0, "movable": True}]},
        {"objects": [{"kind": "box", "x": 0, "y": 0, "colour": "red"}]},
        {"grip": 0},
        {"objects": [{"kind": "box", "x": i, "y": 0} for i in range(41)]},
        [],
    ],
)
def test_bad_worlds_are_refused_in_plain_words(bad):
    with pytest.raises(WorldError):
        World.from_dict(bad)


def test_standing_on_a_box_counts_as_standing():
    sim = stand(World((Object("box", 0, 0, (2, 2, 0.0015)),)))
    assert all(sim.status().feet_down) and not sim.ground_contact().other


def test_a_movable_object_can_be_pushed():
    sim = stand(World((Object("box", 0.7, 0, (0.2, 0.4, 0.5), movable=True, mass=0.3),)))
    box = sim.model.body("object0").id
    start = sim.data.xpos[box][0]
    sim.shove(0, 2.5)
    for _ in range(50):
        sim.step()
    assert sim.data.xpos[box][0] > start + 0.05


def test_the_range_finder_sees_objects_and_not_the_robot_itself():
    assert np.all(stand(seconds=0.02).distances() == BEAM_RANGE)
    seen = stand(World((Object("box", 2, 0, (0.4, 0.4, 0.4)),)), 0.02).distances()
    assert seen[0] == pytest.approx(1.8, abs=0.05) and seen[8] == BEAM_RANGE


def test_ice_makes_a_sliding_robot_slide_further():
    def slide(world):
        sim = stand(world, 0.5)
        sim.shove(0, 0.8)
        x = sim.data.qpos[0]
        for _ in range(30):
            sim.step()
        return sim.data.qpos[0] - x

    normal = slide(World())
    assert slide(World(grip=0.05)) > normal + 0.05
    assert slide(World((Object("ice", 0, 0, (4, 4)),))) > normal + 0.05


def test_normal_grip_can_be_restored():
    sim = stand()
    before = physics_hash(sim.model)
    sim.set_grip(0.1)
    assert physics_hash(sim.model) != before
    sim.set_grip(1)
    assert physics_hash(sim.model) == before


def test_a_limp_leg_gives_no_force_and_heals_exactly():
    sim = stand()
    before = physics_hash(sim.model)
    sim.set_strength("rear left", 0)
    sim.step()
    limp = [sim._actuator_of[m] for m in sim.robot.limbs["rear left"]]
    assert np.all(sim.data.actuator_force[limp] == 0)
    assert np.any(sim.data.actuator_force != 0)
    sim.heal()
    assert physics_hash(sim.model) == before


def test_a_shove_pushes_the_way_it_says():
    sim = stand()
    sim.shove(1.0)
    assert sim.body_velocity()[1] == pytest.approx(1.0, abs=0.1)
