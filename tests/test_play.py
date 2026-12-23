"""These start a real child process, because isolating the app from the simulation is the point."""

import time
from itertools import pairwise

import pytest

from robotlab.play import REST, PlaySession


def wait_for(check, seconds=20):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


@pytest.fixture(scope="module")
def session():
    s = PlaySession("unitree_go1")
    s.start()
    wait_for(lambda: s.frame is not None)
    yield s
    s.stop()


def test_runs_at_real_time(session):
    session.command("resume")
    wait_for(lambda: not session.status["paused"])
    t0, s0 = time.monotonic(), session.status["time"]
    time.sleep(2)
    assert session.status["time"] - s0 == pytest.approx(time.monotonic() - t0, abs=0.25)


def test_pause_freezes_and_resume_continues(session):
    session.command("pause")
    wait_for(lambda: session.status["paused"])
    frozen = session.status["time"]
    time.sleep(0.4)
    assert session.status["time"] == frozen
    session.command("resume")
    wait_for(lambda: session.status["time"] > frozen)


def test_restart_goes_back_to_the_start(session):
    wait_for(lambda: session.status["time"] > 0.5)
    session.command("restart")
    wait_for(lambda: session.status["time"] < 0.5, seconds=3)


def test_unknown_command_is_refused(session):
    with pytest.raises(ValueError, match="explode"):
        session.command("explode")


def test_a_crashed_simulation_comes_back_and_says_so():
    s = PlaySession("unitree_go1")
    s.start()
    wait_for(lambda: s.frame is not None)
    s.use_brain("walker", "My brain", WALKER)
    wait_for(lambda: s.status.get("brain") and s.status["brain"]["id"] == "walker")
    s.process.kill()
    wait_for(lambda: s.status.get("problem"))
    assert "My brain" in s.status["problem"]
    wait_for(lambda: s.status["state"] == "standing")
    s.stop()


WALKER = "src/robotlab/robots/go1/brains/walker.pt"


def test_a_trained_brain_walks_where_it_is_steered(session):
    session.use_brain("walker", "Pre-trained", WALKER)
    session.steer(0.5, 0, 0)
    wait_for(lambda: session.status["brain"]["id"] == "walker")
    wait_for(lambda: session.status["state"] == "walking")
    wait_for(lambda: 0.35 < session.status["walking_speed"] < 0.65)
    assert session.status["asked"] == [0.5, 0, 0]
    session.steer(0, 0, 0)
    wait_for(lambda: session.status["state"] == "standing")


def test_steering_is_kept_within_what_was_trained(session):
    session.steer(99, -99, 99)
    wait_for(lambda: session.status["asked"] == [1.0, -1.0, 0.5])
    session.steer(0, 0, 0)
    with pytest.raises(ValueError):
        session.steer(float("nan"), 0, 0)


def test_a_broken_brain_file_keeps_the_old_brain(session, tmp_path):
    (tmp_path / "bad.pt").write_text("hello")
    before = session.status["brain"]
    session.use_brain("bad", "Bad", str(tmp_path / "bad.pt"))
    wait_for(lambda: session.status["problem"])
    assert "not a Robot Brain Lab brain" in session.status["problem"]
    assert session.status["brain"] == before and session.status["state"] != "stopped"


def test_damage_slippery_floors_and_healing(session):
    session.limb("rear left", 0)
    session.grip(0.1)
    session.limb("tail", 0)  # there is no tail: ignored
    wait_for(lambda: session.status["weak"] == {"rear left": 0.0})
    wait_for(lambda: session.status["grip"] == 0.1)
    session.command("heal")
    wait_for(lambda: session.status["weak"] == {} and session.status["grip"] == 1)


def test_the_arena_shows_two_brains_and_shoves_both(session):
    from robotlab.play import brain_choice
    from robotlab.view import unpack_frame

    one = len(unpack_frame(session.frame)["poses"])
    session.use_brain("walker", "Pre-trained", WALKER)
    version = session.set_stage(rival=brain_choice("stand", "Resting rule", None))
    wait_for(lambda: unpack_frame(session.frame)["version"] == version)
    assert len(unpack_frame(session.frame)["poses"]) == 2 * one
    wait_for(lambda: session.status["rival"])
    session.shove(3, 0)
    wait_for(lambda: session.status["rival"]["state"] == "fallen")
    session.set_stage(rival=None)
    wait_for(lambda: session.status["rival"] is None)


def test_changing_machine_and_world(session):
    from robotlab.worlds import PRESETS

    session.set_stage(robot="drone", world=PRESETS["gates"].to_dict(), brain=dict(REST))
    wait_for(lambda: "Quadcopter" in session.status["message"])
    session.height(1.5)
    wait_for(lambda: session.status["target_height"] == 1.5)
    session.set_stage(robot="unitree_go1", world={})
    wait_for(lambda: "Go1" in session.status["message"])


def test_the_status_holds_every_step_since_the_last_one(session):
    """The page draws speed and foot contacts from these, 50 times a second."""
    session.command("resume")
    seen = []

    def look():
        if not seen or session.status is not seen[-1]:
            seen.append(session.status)

    stop = session.subscribe(look)
    wait_for(lambda: len(seen) > 8)
    stop()
    samples = [s for status in seen[2:8] for s in status["samples"]]
    times = [s[0] for s in samples]
    assert len(times) >= 25
    assert all(0.015 < b - a < 0.025 for a, b in pairwise(times))
    _, speed, turning, height, feet = samples[-1]
    assert abs(speed) < 3 and abs(turning) < 5 and 0.1 < height < 0.5 and 0 <= feet < 16


def test_a_robot_flat_on_its_belly_has_fallen():
    """Its back is level, so the tilt alone would call it "finding its balance" for ever."""
    from robotlab.library import open_brain
    from robotlab.play import GET_UP_AFTER, Player
    from robotlab.simulation import Simulation

    player = Player(Simulation("unitree_go1", open_brain(None, "unitree_go1")), dict(REST))
    for limb in player.sim.robot.limbs:
        player.sim.set_strength(limb, 0)
    states = []
    for _ in range(round((2 + GET_UP_AFTER) / player.sim.decision_seconds)):
        player.step()
        states.append(player.describe()["state"])
    assert player.sim.status().tilt_degrees < 45
    assert "fallen" in states
    assert states[0] != "fallen" != states[25]  # half a second down is no fall yet
    assert player.sim.data.time < len(states) * player.sim.decision_seconds  # it started again


def test_starting_again_does_not_look_like_a_slow_computer(session):
    """The simulated clock jumps back to zero after a fall. The speed on screen must not."""
    session.set_stage(robot="unitree_go1", world={}, brain=dict(REST), rival=None)
    wait_for(lambda: session.status["time"] > 1.5)
    session.shove(3, 0)
    wait_for(lambda: session.status["time"] < 1)
    speeds, until = [], time.monotonic() + 1.5
    while time.monotonic() < until:
        speeds.append(session.status["speed"])
        time.sleep(0.02)
    assert min(speeds) > 0.3


def flag_player(brain, world):
    from robotlab.play import Player, brain_choice
    from robotlab.simulation import Simulation

    return Player(Simulation("unitree_go1", brain, world), brain_choice("x", "x", "x.pt"))


def test_reaching_the_flag_is_timed_and_starts_again():
    from robotlab.brains import StandBrain
    from robotlab.worlds import World

    brain = StandBrain(12)
    brain.seeks_flag = True
    player = flag_player(brain, World(flag=(1.5, 0.0)))
    for _ in range(50):
        player.step()
    assert player.describe()["flag"]["distance"] == pytest.approx(1.5, abs=0.1)
    player.sim.data.qpos[0] = 1.3
    player.step()
    news = player.describe()
    assert news["state"] == "arrived" and "reached the flag in 1.0 s" in news["message"]
    assert news["flag"] | {"distance": 0} == {
        "distance": 0, "seeks": True, "tries": 1, "reached": 1,
        "last": pytest.approx(1.02), "best": pytest.approx(1.02), "allowed": 10.0,
    }  # fmt: skip
    frozen = player.sim.data.time
    player.step()
    assert player.sim.data.time == frozen  # it waits, so that you can see it
    for _ in range(200):
        player.step()
    assert player.describe()["flag"]["distance"] == pytest.approx(1.5, abs=0.1)
    assert player.describe()["flag"]["tries"] == 1


def test_running_out_of_time_and_falling_count_as_failed_tries():
    from robotlab.brains import StandBrain
    from robotlab.worlds import World

    brain = StandBrain(12)
    brain.seeks_flag = True
    player = flag_player(brain, World(flag=(1.5, 0.0)))
    player.sim.data.time = 9.99
    player.step()
    assert "ran out of time" in player.describe()["message"]
    assert (player.tries, player.reached) == (1, 0)
    for _ in range(100):
        player.step()
    player.sim.data.qpos[3:7] = 0, 1, 0, 0  # on its back
    for _ in range(250):
        player.step()
    assert (player.tries, player.reached) == (2, 0)


def test_your_own_steering_has_no_time_limit():
    from robotlab.brains import StandBrain
    from robotlab.worlds import World

    player = flag_player(StandBrain(12), World(flag=(1.5, 0.0)))
    player.sim.data.time = 100
    player.step()
    assert player.tries == 0
    assert player.describe()["flag"]["allowed"] is None


def test_nobody_steers_a_brain_that_is_on_its_way_to_a_flag():
    from robotlab.brains import StandBrain
    from robotlab.worlds import World

    brain = StandBrain(12)
    brain.seeks_flag = True
    for flag, asked in (((3.0, 0.0), (0, 0, 0)), (None, (0.5, 0, 0))):
        sim = flag_player(brain, World(flag=flag)).sim
        sim.command = (0.5, 0.0, 0.0)
        assert sim.asked == asked


def test_a_flag_brain_without_a_flag_goes_where_it_is_steered():
    from robotlab.brains import StandBrain
    from robotlab.worlds import World

    brain = StandBrain(12)
    brain.seeks_flag = True
    sim = flag_player(brain, World()).sim
    assert sim.wanted() == (0, 0, 0) and sim.to_flag().tolist() == [0, 0]
    sim.command = (sim.robot.steer_limits[0], 0.0, 0.0)
    assert sim.to_flag() == pytest.approx([3, 0])
    assert sim.wanted()[0] == pytest.approx(sim.robot.steer_limits[0])
    sim.command = (0.0, 0.0, 0.5)
    assert sim.to_flag()[1] > 0
