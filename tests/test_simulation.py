import numpy as np
import pytest
import torch

from robotlab.brains import BrainError, StandBrain
from robotlab.simulation import Simulation


@pytest.fixture
def sim():
    return Simulation("unitree_go1", StandBrain(12))


def test_dog_stands_for_ten_seconds(sim):
    for _ in range(500):
        sim.step()
    s = sim.status()
    assert s.time == pytest.approx(10.0)
    assert 0.24 < s.height < 0.32
    assert s.tilt_degrees < 3
    assert s.feet_down == (True, True, True, True)
    assert not s.fallen


def test_dog_does_not_slowly_sink_or_creep(sim):
    """Soft motors sag. Holding still at 10 s is not enough: check again a minute later."""
    for _ in range(500):
        sim.step()
    settled, place = sim.status(), sim.data.qpos[:2].copy()
    for _ in range(3000):
        sim.step()
    later = sim.status()
    assert later.tilt_degrees < 3
    assert later.height == pytest.approx(settled.height, abs=0.005)
    assert np.linalg.norm(sim.data.qpos[:2] - place) < 0.01


def test_reset_repeats_exactly(sim):
    def run():
        sim.reset()
        for _ in range(50):
            sim.step()
        return sim.data.qpos.copy()

    np.testing.assert_array_equal(run(), run())


def test_reset_also_resets_the_brain():
    calls = []

    class Spy(StandBrain):
        def reset(self, env_ids=None):
            calls.append(env_ids)

    sim = Simulation("unitree_go1", Spy(12))
    calls.clear()
    sim.reset()
    assert calls == [None]


def test_observation_is_batched_and_named(sim):
    obs = sim.observe()
    assert {k: tuple(v.shape) for k, v in obs.items()} == {
        "body_velocity": (1, 3),
        "body_rotation": (1, 3),
        "gravity": (1, 3),
        "joint_positions": (1, 12),
        "joint_speeds": (1, 12),
        "last_action": (1, 12),
        "command": (1, 3),
    }
    assert all(v.dtype == torch.float32 for v in obs.values())
    assert obs["gravity"][0, 2] == pytest.approx(-1, abs=1e-3)
    assert obs["joint_positions"].abs().max() < 1e-6


def test_lying_on_its_side_counts_as_fallen(sim):
    sim.data.qpos[3:7] = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]
    sim.refresh()
    assert sim.status().fallen
    assert sim.status().tilt_degrees == pytest.approx(90, abs=0.1)


def test_a_broken_brain_stops_with_a_clear_error():
    class Broken(StandBrain):
        def act(self, obs):
            return torch.full((1, 12), float("nan"))

    with pytest.raises(BrainError):
        Simulation("unitree_go1", Broken(12)).step()


def test_command_reaches_the_brain(sim):
    sim.command = (0.5, 0.0, -0.2)
    assert sim.observe()["command"].tolist() == [pytest.approx([0.5, 0.0, -0.2])]


def test_start_can_be_varied():
    from robotlab.simulation import Start

    s = Simulation("unitree_go1", StandBrain(12))
    s.reset(Start(yaw=np.pi / 2, joint_offsets=np.full(12, 0.05), lift=0.02, velocity=(0.1, 0.0)))
    assert s.observe()["joint_positions"][0].tolist() == pytest.approx([0.05] * 12, abs=1e-6)
    assert s.data.qpos[2] == pytest.approx(0.298)
    assert s.data.qvel[0] == pytest.approx(0.1)
    np.testing.assert_allclose(s.data.xmat[s.trunk].reshape(3, 3)[:, 0], [0, 1, 0], atol=1e-9)


def test_a_hill_and_a_load_are_felt_and_can_be_taken_away():
    import math

    import numpy as np

    from robotlab.library import rest_brain
    from robotlab.physics import physics_hash

    sim = Simulation("unitree_go1", rest_brain("unitree_go1"))
    healthy = physics_hash(sim.model)
    before, mass = sim.observe()["gravity"].clone(), sim.model.body_subtreemass[0]
    sim.set_slope(10)
    felt = sim.observe()["gravity"][0]
    # A body that stands along a hill feels "down" pointing backwards when it faces uphill
    assert float(felt[0]) == pytest.approx(-math.sin(math.radians(10)), abs=1e-3)
    sim.set_load(5)
    assert sim.model.body_subtreemass[0] == pytest.approx(mass + 5)
    sim.heal()
    np.testing.assert_allclose(sim.observe()["gravity"], before, atol=1e-6)
    assert sim.model.body_subtreemass[0] == pytest.approx(mass)
    assert physics_hash(sim.model) == healthy


def test_a_load_presses_harder_on_the_ground():
    from robotlab.library import rest_brain

    sim = Simulation("rover", rest_brain("rover"))

    def weight():
        for _ in range(100):
            sim.step()
        return sum(abs(sim.data.efc_force[c.efc_address]) for c in sim.data.contact)

    light = weight()
    sim.set_load(2)
    assert weight() > light * 1.1
