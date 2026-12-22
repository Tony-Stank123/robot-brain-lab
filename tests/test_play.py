"""These start a real child process, because isolating the app from the simulation is the point."""

import time

import pytest

from robotlab.play import PlaySession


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


def test_a_crashed_simulation_is_reported_not_hidden():
    s = PlaySession("unitree_go1")
    s.start()
    wait_for(lambda: s.frame is not None)
    s.process.kill()
    wait_for(lambda: s.status["state"] == "stopped")
    assert "stopped" in s.status["message"]
    s.stop()
