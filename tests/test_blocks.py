"""The block compiler, checked against a separate, slow and simple interpreter."""

import math

import pytest
import torch

from robotlab.blocks import BlockError, compile_blocks, motor_choices, sense_choices, starter
from robotlab.programs import CodeBrain, check_brain, example_senses
from robotlab.robots import load_robot


def interpret(graph, robot_id, history):
    """Work out the drawing for one robot, one block at a time, with plain numbers."""
    robot = load_robot(robot_id)
    senses, motors, memory, out = sense_choices(robot), motor_choices(robot), {}, []
    nodes = {n["id"]: n for n in graph["nodes"]}

    def value(id, port, now, step):
        return sum(
            signal(k["from"], now, step)
            for k in graph["links"]
            if k["to"] == id and k["port"] == port
        )

    def signal(id, now, step):
        if (id, step) in memory:
            return memory[id, step]
        n = nodes[id]
        s, kind = n["settings"], n["kind"]
        get = lambda port: value(id, port, now, step)
        before = memory.get((id, step - 1), 0.0)
        if kind == "sense":
            name, i, _ = senses[s["sense"]]
            result = float(now[name][i])
        elif kind == "number":
            result = s["value"]
        elif kind == "rhythm":
            result = math.sin(2 * math.pi * (step * 0.02 * s["speed"] + s["shift"]))
        elif kind == "gain":
            result = get("in") * s["times"] + s["plus"]
        elif kind == "product":
            result = get("a") * get("b")
        elif kind == "limit":
            result = min(max(get("in"), s["low"]), s["high"])
        elif kind == "compare":
            result = 1.0 if get("in") > s["than"] else 0.0
        elif kind == "choose":
            result = get("yes") if get("test") > 0.5 else get("no")
        elif kind == "smooth":
            result = before + min(0.02 / s["seconds"], 1) * (get("in") - before)
        elif kind == "total":
            result = min(max(before + 0.02 * get("in"), -s["limit"]), s["limit"])
        memory[id, step] = result
        return result

    for step, now in enumerate(history):
        action = [0.0] * len(robot.motors)
        for id, n in nodes.items():
            if n["kind"] == "motor":
                for m in motors[n["settings"]["motors"]]:
                    action[m] += value(id, "in", now, step) * n["settings"]["times"]
            else:
                signal(id, now, step)
        out.append(action)
    return torch.tensor(out)


EVERY_BLOCK = {
    "nodes": [
        {"id": "lean", "kind": "sense", "settings": {"sense": "gravity.0"}},
        {"id": "speed", "kind": "sense", "settings": {"sense": "command.0"}},
        {"id": "one", "kind": "number", "settings": {"value": 0.3}},
        {"id": "beat", "kind": "rhythm", "settings": {"speed": 1.7, "shift": 0.2}},
        {"id": "g", "kind": "gain", "settings": {"times": -2.0, "plus": 0.1}},
        {"id": "p", "kind": "product", "settings": {}},
        {"id": "l", "kind": "limit", "settings": {"low": -0.5, "high": 0.8}},
        {"id": "c", "kind": "compare", "settings": {"than": 0.0}},
        {"id": "if", "kind": "choose", "settings": {}},
        {"id": "s", "kind": "smooth", "settings": {"seconds": 0.1}},
        {"id": "t", "kind": "total", "settings": {"limit": 0.05}},
        {"id": "m1", "kind": "motor", "settings": {"motors": "All calves", "times": 0.5}},
        {"id": "m2", "kind": "motor", "settings": {"motors": "Front left", "times": 1.0}},
    ],
    "links": [
        {"from": "lean", "to": "g", "port": "in"},
        {"from": "one", "to": "g", "port": "in"},
        {"from": "g", "to": "p", "port": "a"},
        {"from": "beat", "to": "p", "port": "b"},
        {"from": "p", "to": "l", "port": "in"},
        {"from": "speed", "to": "c", "port": "in"},
        {"from": "c", "to": "if", "port": "test"},
        {"from": "l", "to": "if", "port": "yes"},
        {"from": "one", "to": "if", "port": "no"},
        {"from": "if", "to": "s", "port": "in"},
        {"from": "lean", "to": "t", "port": "in"},
        {"from": "s", "to": "m1", "port": "in"},
        {"from": "t", "to": "m1", "port": "in"},
        {"from": "t", "to": "m2", "port": "in"},
    ],
}


def test_the_compiler_agrees_with_the_interpreter():
    sizes = load_robot("unitree_go1").senses
    steps = [example_senses(sizes, 5, seed) for seed in range(40)]
    brain = CodeBrain(compile_blocks(EVERY_BLOCK, "unitree_go1"), 12)
    compiled = torch.stack([brain.act(s) for s in steps], dim=1)
    for robot in range(5):
        alone = [{k: v[robot].tolist() for k, v in s.items()} for s in steps]
        expected = interpret(EVERY_BLOCK, "unitree_go1", alone)
        torch.testing.assert_close(compiled[robot], expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("robot", ["unitree_go1", "rover", "drone"])
def test_starters_can_be_used_as_instincts(robot):
    machine = load_robot(robot)
    brain = CodeBrain(compile_blocks(starter(robot), robot), len(machine.motors))
    check_brain(brain, machine.senses, training=True)


@pytest.mark.parametrize("robot, least", [("rover", 10), ("drone", 10)])
def test_starters_pass_the_moving_test(robot, least):
    from robotlab.evaluate import evaluate, suite_for

    brain = CodeBrain(compile_blocks(starter(robot), robot), 4)
    assert evaluate(brain, robot, suite_for(robot)).successes >= least


def change(**settings):
    nodes = [
        dict(n, settings=n["settings"] | settings.get(n["id"], {})) for n in EVERY_BLOCK["nodes"]
    ]
    return {"nodes": nodes, "links": EVERY_BLOCK["links"]}


@pytest.mark.parametrize(
    "graph, words, node",
    [
        ({"nodes": [], "links": []}, "Nothing moves yet", None),
        (change(beat={"speed": 1000}), "Times a second", "beat"),
        (change(lean={"sense": "smell"}), "Choose a sense", "lean"),
        (change(one={"value": "__import__('os')"}), "Value", "one"),
        (
            {
                **EVERY_BLOCK,
                "links": [*EVERY_BLOCK["links"], {"from": "p", "to": "g", "port": "in"}],
            },
            "circle",
            "g",
        ),
        ({"nodes": [{"id": "a", "kind": "trot"}], "links": []}, "only fits", "a"),
    ],
)
def test_wrong_drawings_name_the_block(graph, words, node):
    robot = "rover" if words == "only fits" else "unitree_go1"
    with pytest.raises(BlockError, match=words) as e:
        compile_blocks(graph, robot)
    assert node in (None, e.value.node)
