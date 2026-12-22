from dataclasses import replace

import numpy as np
import pytest

from robotlab.brains import StandBrain
from robotlab.evaluate import WALK_FLAT, Report, Trial, evaluate, run_trial, start_for
from robotlab.simulation import Simulation

GOOD = Trial(
    trial=0,
    fell=False,
    seconds=10.0,
    speed=0.5,
    sideways=0.0,
    distance=5.0,
    height=0.28,
    work_per_metre=80.0,
    lifts_per_second=(2.5, 2.5, 2.5, 2.5),
    body_contact_share=0.0,
    foot_slip=0.03,
)


def report(*trials):
    return Report(suite=WALK_FLAT, trials=tuple(trials))


def test_suite_is_the_one_agreed_in_the_plan():
    s = WALK_FLAT
    assert (s.name, s.command, s.seconds, s.trials, s.needed, s.tolerance) == (
        "walk-flat@1",
        (0.5, 0.0, 0.0),
        10.0,
        10,
        9,
        0.15,
    )


@pytest.mark.parametrize(
    "speed,ok", [(0.36, True), (0.64, True), (0.34, False), (0.66, False), (0.0, False)]
)
def test_speed_must_be_within_the_tolerance(speed, ok):
    assert WALK_FLAT.passes(replace(GOOD, speed=speed)) is ok


def test_a_fall_fails_the_trial_even_at_the_right_speed():
    assert not WALK_FLAT.passes(replace(GOOD, fell=True, seconds=9.9))


def test_nine_of_ten_passes_and_eight_does_not():
    bad = replace(GOOD, fell=True)
    assert report(*[GOOD] * 9, bad).follows_command
    assert not report(*[GOOD] * 8, bad, bad).follows_command


@pytest.mark.parametrize(
    "cheat,word",
    [
        ({"lifts_per_second": (2.5, 2.5, 0.2, 2.5)}, "rear right"),
        ({"body_contact_share": 0.2}, "body"),
        ({"foot_slip": 0.4}, "slid"),
        ({"height": 0.15}, "crouches"),
    ],
)
def test_cheating_is_caught_even_when_the_speed_is_right(cheat, word):
    r = report(*[replace(GOOD, **cheat)] * 10)
    assert r.follows_command
    assert not r.passed
    assert any(word in p for p in r.problems)


def test_good_walking_has_no_problems():
    r = report(*[GOOD] * 10)
    assert r.passed and r.problems == []


def test_starts_differ_between_trials_but_repeat_exactly():
    a, b = start_for(WALK_FLAT, 0, 12), start_for(WALK_FLAT, 1, 12)
    assert a.yaw != b.yaw
    np.testing.assert_array_equal(a.joint_offsets, start_for(WALK_FLAT, 0, 12).joint_offsets)


def test_standing_still_fails_although_it_never_falls():
    """The trap from Phase 0: "never falls" means nothing on its own."""
    r = evaluate(StandBrain(12), robot="unitree_go1", suite=replace(WALK_FLAT, trials=2, needed=2))
    assert not any(t.fell for t in r.trials)
    assert not r.follows_command and not r.passed


def test_being_knocked_over_counts_as_a_fall():
    def shove(sim):
        if round(sim.data.time / sim.decision_seconds) == 50:
            sim.data.qvel[2:4] = 2, 25  # thrown up and rolled, one second in

    sim = Simulation("unitree_go1", StandBrain(12))
    t = run_trial(sim, WALK_FLAT, 0, on_step=shove)
    assert t.fell
    assert 1 < t.seconds < 3  # the trial stops at the fall
