import pytest

from robotlab.brains import RestBrain, StandBrain
from robotlab.learned import LearnedBrain
from robotlab.physics import physics_hash
from robotlab.robots import load_robot
from robotlab.torture import Result, challenges, report, torture


@pytest.fixture(scope="module")
def walker():
    return torture(LearnedBrain.load(load_robot("unitree_go1").pretrained_path), "unitree_go1")


def group(result, name):
    return next(g for g in result["groups"] if g["name"] == name)


def test_a_trained_dog_beats_one_that_only_stands(walker):
    standing = torture(StandBrain(12), "unitree_go1")
    assert walker["score"] > 40 and standing["score"] == 0  # standing still never scores


def test_the_same_brain_always_gets_the_same_score(walker):
    again = torture(LearnedBrain.load(load_robot("unitree_go1").pretrained_path), "unitree_go1")
    assert again == walker


def test_the_first_trial_after_an_injury_starts_healthy():
    from robotlab.simulation import Simulation
    from robotlab.torture import _try

    sim = Simulation("unitree_go1", StandBrain(12))
    before = physics_hash(sim.model)
    limp = next(c for c in challenges("unitree_go1") if c.group == "Broken parts")
    _try(sim, limp, 0)
    assert physics_hash(sim.model) != before
    healthy = type(limp)("Shoves", "none", lambda *_: None)
    _try(sim, healthy, 0)
    assert physics_hash(sim.model) == before


def test_every_group_counts_the_same_however_many_tests_it_has():
    results = [Result("A", str(i), 3, 3, 3, None) for i in range(9)] + [
        Result("B", "x", 3, 3, 0, None)
    ]
    assert report("unitree_go1", results)["score"] == 50


@pytest.mark.parametrize("name", ["drone", "rover"])
def test_other_machines_get_tests_that_fit_them(name):
    groups = {c.group for c in challenges(name)}
    assert ("Slippery floor" in groups) == (name == "rover")
    result = torture(RestBrain(4), name)
    assert {g["name"] for g in result["groups"]} == groups


def test_a_brain_that_follows_a_flag_is_not_judged_on_steering():
    """It would score 0 for something it never learned."""
    from robotlab.brains import StandBrain

    brain = StandBrain(12)
    brain.seeks_flag = True
    with pytest.raises(ValueError, match="flag"):
        torture(brain, "unitree_go1")
