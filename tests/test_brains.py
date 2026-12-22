import pytest
import torch

from robotlab.brains import Brain, BrainError, StandBrain, checked_act


def obs(n):
    return {"joint_positions": torch.zeros(n, 12)}


@pytest.mark.parametrize("n", [1, 2, 64])
def test_stand_brain_does_nothing_when_already_in_the_standing_pose(n):
    brain = StandBrain(motors=12)
    brain.reset()
    action = brain.act(obs(n))
    assert action.shape == (n, 12)
    assert torch.count_nonzero(action) == 0


def test_stand_brain_satisfies_the_brain_interface():
    assert isinstance(StandBrain(motors=12), Brain)


class Fixed:
    def __init__(self, value):
        self.value = value

    def reset(self, env_ids=None): ...

    def act(self, obs):
        return self.value


def test_wrong_shape_is_refused_with_a_plain_message():
    with pytest.raises(BrainError, match=r"12 numbers.*got.*\(1, 11\)"):
        checked_act(Fixed(torch.zeros(1, 11)), obs(1), motors=12)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nan_or_infinity_is_refused_and_names_the_motor(bad):
    action = torch.zeros(1, 12)
    action[0, 4] = bad
    with pytest.raises(BrainError, match="motor 4"):
        checked_act(Fixed(action), obs(1), motors=12)


def test_stand_brain_pushes_back_harder_the_longer_a_joint_sags():
    brain = StandBrain(motors=12)
    sagging = {"joint_positions": torch.full((1, 12), -0.1)}
    first, second = brain.act(sagging).clone(), brain.act(sagging).clone()
    assert torch.all(first > 0) and torch.all(second > first)


def test_stand_brain_correction_is_limited():
    brain = StandBrain(motors=12)
    for _ in range(10_000):
        action = brain.act({"joint_positions": torch.full((1, 12), -1.0)})
    assert action.max() <= brain.max_correction


def test_reset_clears_memory_only_for_the_listed_robots():
    brain = StandBrain(motors=12)
    brain.act({"joint_positions": torch.full((3, 12), -0.1)})
    brain.reset(torch.tensor([1]))
    action = brain.act(obs(3))
    assert torch.count_nonzero(action[1]) == 0
    assert torch.all(action[[0, 2]] > 0)
