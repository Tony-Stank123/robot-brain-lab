import itertools

import pytest
import torch

from robotlab.brains import Brain
from robotlab.learned import SENSES, LearnedBrain, brain_from_actor


def actor_state(inputs=48, hidden=(8, 4), outputs=12):
    """The same names and shapes that the PPO library saves."""
    torch.manual_seed(0)
    sizes = [inputs, *hidden, outputs]
    state = {}
    for i, (a, b) in enumerate(itertools.pairwise(sizes)):
        state[f"mlp.{2 * i}.weight"] = torch.randn(b, a)
        state[f"mlp.{2 * i}.bias"] = torch.randn(b)
    state["obs_normalizer._mean"] = torch.randn(1, inputs)
    state["obs_normalizer._std"] = torch.rand(1, inputs) + 0.5
    state["distribution.std_param"] = torch.ones(outputs)
    return state


def senses(n=1, seed=1):
    torch.manual_seed(seed)
    return {name: torch.randn(n, size) for name, size in SENSES.items()}


@pytest.fixture
def brain():
    return LearnedBrain(
        brain_from_actor(actor_state(), robot="unitree_go1", physics="abc", steps=5)
    )


def test_it_is_a_brain(brain):
    assert isinstance(brain, Brain)
    assert brain.act(senses(3)).shape == (3, 12)


def test_matches_the_training_network_exactly(brain):
    """Rebuild the network with the training library and compare. A wrong constant shows up here."""
    pytest.importorskip("rsl_rl")
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    obs = senses(16)
    flat = TensorDict({"actor": torch.cat([obs[s] for s in SENSES], dim=1)}, batch_size=[16])
    model = MLPModel(
        flat,
        {"actor": ["actor"]},
        "actor",
        12,
        (8, 4),
        "elu",
        True,
        {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    )
    model.load_state_dict(actor_state(), strict=False)
    model.eval()
    torch.testing.assert_close(brain.act(obs), model(flat))


def test_senses_are_used_by_name_not_by_order(brain):
    obs = senses()
    torch.testing.assert_close(brain.act(obs), brain.act(dict(reversed(obs.items()))))


def test_save_and_load_round_trip(brain, tmp_path):
    brain.save(tmp_path / "dog.pt")
    again = LearnedBrain.load(tmp_path / "dog.pt")
    torch.testing.assert_close(again.act(senses()), brain.act(senses()))
    assert again.info["robot"] == "unitree_go1" and again.info["steps"] == 5


def test_a_file_containing_code_is_refused(tmp_path):
    """Ordinary PyTorch files can run code when opened. Brain files must not."""

    class Sneaky:
        def __reduce__(self):
            return (print, ("code ran",))

    torch.save({"format": "robotlab/brain", "x": Sneaky()}, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="not a Robot Brain Lab brain"):
        LearnedBrain.load(tmp_path / "bad.pt")


def test_unrelated_file_is_refused(tmp_path):
    torch.save({"hello": 1}, tmp_path / "x.pt")
    with pytest.raises(ValueError, match="not a Robot Brain Lab brain"):
        LearnedBrain.load(tmp_path / "x.pt")
