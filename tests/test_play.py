"""These start a real child process, because isolating the app from the simulation is the point."""

import time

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
