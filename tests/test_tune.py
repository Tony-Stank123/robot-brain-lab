import copy
import time

import pytest

from robotlab.blocks import starter
from robotlab.judge import judge
from robotlab.tune import TuningDesk, numbers_of, score, tune

DOG = {"name": "x", "robot": "unitree_go1", "kind": "blocks", "sensors": {}}


def dog() -> dict:
    return DOG | {"blocks": starter("unitree_go1")}


def test_practice_makes_the_block_dog_better_and_every_try_is_real():
    news = []
    before = dog()
    tune(copy.deepcopy(before), 20, 0, news.append)
    assert len(news) == 21
    kept = [n for n in news if n["kept"]]
    assert kept[-1]["score"] > kept[0]["score"] + 10
    assert [k["score"] for k in kept] == sorted(k["score"] for k in kept)
    assert score(dog() | {"blocks": kept[-1]["blocks"]}) == kept[-1]["score"]


def test_numbers_stay_within_what_a_block_allows():
    blocks = starter("unitree_go1")
    names = [name for _, name, _, _ in numbers_of(blocks)]
    assert names == ["speed", "lift", "stride"]
    news = []
    tune(dog(), 6, 1, news.append)
    for n in news:
        for i, name, low, high in numbers_of(n.get("blocks", blocks)):
            assert low <= n.get("blocks", blocks)["nodes"][i]["settings"].get(name, 1) <= high


def test_nothing_to_change():
    blocks = {"nodes": [{"id": "a", "kind": "product", "settings": {}}], "links": []}
    with pytest.raises(ValueError, match="no numbers"):
        tune(dog() | {"blocks": blocks}, 1, 0, print)


def test_the_desk_reports_tries_and_can_stop():
    desk = TuningDesk()
    desk.start(dog(), tries=500)
    with pytest.raises(RuntimeError):
        desk.start(dog())
    end = time.time() + 60
    while len(desk.state()["tries"]) < 2 and time.time() < end:
        time.sleep(0.1)
    desk.stop()
    state = desk.state()
    assert state["state"] == "done" and len(state["tries"]) >= 2 and state["blocks"]


FOLLOW = """
import torch
WEIGHT = 1.0
def reward(world):
    wrong = (world.body_velocity[:, 0] - world.command[:, 0]).square()
    return torch.exp(-wrong / 0.1)
"""
LEVEL = """
import torch
WEIGHT = 0.5
def reward(world):
    return torch.exp(-world.gravity[:, :2].square().sum(dim=1) / 0.05)
"""


def test_the_judge_finds_a_loophole():
    good, bad = judge("follow", FOLLOW, "unitree_go1"), judge("level", LEVEL, "unitree_go1")
    assert good["good"] is True
    assert bad["good"] is False
    assert next(r["label"] for r in bad["rows"]) == "Does what you ask"
    assert abs(bad["rows"][0]["speed"] - 0.5) < 0.1 and abs(bad["rows"][1]["speed"]) < 0.05


@pytest.mark.parametrize("robot", ["rover", "drone"])
def test_the_judge_works_for_every_machine(robot):
    assert judge("follow", FOLLOW, robot)["good"] is True
