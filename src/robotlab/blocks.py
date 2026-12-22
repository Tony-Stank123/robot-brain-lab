"""Turn a drawing of connected blocks into a Python brain.

The Python is what actually runs, in play and in training, so "Show me the code" shows the real thing.

A drawing is {"nodes": [{"id", "kind", "settings", "x", "y"}], "links": [{"from", "to", "port"}]}. Several links
into the same port are added together. A port with no link counts as 0.
"""

import math
from dataclasses import dataclass
from typing import Any

import mujoco

from .programs import ProgramError
from .robots import load_robot
from .robots.base import Robot

STEP = 0.02  # seconds between decisions


class BlockError(ProgramError):
    """The drawing can't be used. `node` says which block to look at."""

    def __init__(self, message: str, node: str | None = None):
        super().__init__(message)
        self.node = node


@dataclass(frozen=True)
class Setting:
    name: str
    label: str
    default: Any
    low: float = -100.0
    high: float = 100.0
    choices: str = ""  # "senses" or "motors" when it is picked from a list


@dataclass(frozen=True)
class Block:
    label: str
    help: str
    ports: tuple[tuple[str, str], ...] = ()  # inputs: name and label
    settings: tuple[Setting, ...] = ()
    output: bool = True
    only: str = ""  # the one kind of machine it fits


BLOCKS = {
    "sense": Block("Sense", "Something the machine feels.", settings=(Setting("sense", "Which", "", choices="senses"),)),
    "number": Block("Number", "Always the same number.", settings=(Setting("value", "Value", 1.0),)),
    "rhythm": Block(
        "Rhythm",
        "Swings between -1 and 1 again and again.",
        settings=(Setting("speed", "Times a second", 2.0, 0, 10), Setting("shift", "Start at", 0.0, 0, 1)),
    ),
    "gain": Block(
        "Multiply",
        "Makes a signal stronger, weaker or opposite.",
        (("in", "Signal"),),
        (Setting("times", "Times", 1.0), Setting("plus", "Then add", 0.0)),
    ),
    "product": Block("Multiply together", "One signal times another.", (("a", "First"), ("b", "Second"))),
    "limit": Block(
        "Limit",
        "Keeps a signal between two numbers.",
        (("in", "Signal"),),
        (Setting("low", "Lowest", -1.0), Setting("high", "Highest", 1.0)),
    ),
    "compare": Block(
        "Is it more than", "Gives 1 for yes and 0 for no.", (("in", "Signal"),), (Setting("than", "More than", 0.0),)
    ),
    "choose": Block(
        "If", "Lets one of two signals through.", (("test", "If this is 1"), ("yes", "Then"), ("no", "Otherwise"))
    ),
    "smooth": Block(
        "Smooth", "Follows a signal slowly, so jumps become slopes.", (("in", "Signal"),),
        (Setting("seconds", "Seconds", 0.2, 0.02, 10),),
    ),
    "total": Block(
        "Add up over time", "Keeps adding, so small errors grow until they are fixed.", (("in", "Signal"),),
        (Setting("limit", "Never past", 1.0, 0, 100),),
    ),
    "motor": Block(
        "Move motors", "Sends a signal to motors. 0 is the resting pose.", (("in", "Signal"),),
        (Setting("motors", "Which", "", choices="motors"), Setting("times", "Times", 1.0)), output=False,
    ),
    "trot": Block(
        "Trot",
        "A ready-made step: diagonal legs swing together.",
        (("forward", "Forward speed"), ("side", "Sideways speed"), ("turn", "Turning speed")),
        (
            Setting("speed", "Steps a second", 3.0, 0.5, 5),
            Setting("lift", "Lift", 1.0, 0, 3),
            Setting("stride", "Stride", 1.0, 0, 3),
        ),
        output=False,
        only="legs",
    ),
    "drive": Block(
        "Drive",
        "Turns speed and turning into wheel speeds, faster on one side to turn.",
        (("forward", "Forward speed"), ("turn", "Turning speed")),
        (Setting("grip", "Extra for turning", 2.0, 0, 10),),
        output=False,
        only="wheels",
    ),
    "fly": Block(
        "Fly",
        "Keeps a drone level and leans it to move.",
        (("forward", "Forward speed"), ("side", "Sideways speed"), ("turn", "Turning speed"), ("height", "Climb by")),
        (Setting("lean", "Lean", 1.0, 0, 3), Setting("strength", "Strength", 1.0, 0.1, 5)),
        output=False,
        only="rotors",
    ),
}  # fmt: skip


def sense_choices(
    robot: Robot, sensors: dict[str, tuple[str, ...]] | None = None
) -> dict[str, tuple[str, int, str]]:
    """Every single number a block can feel: id -> (sense, position, label)."""
    named = {
        "command": ("Asked speed, forward", "Asked speed, left", "Asked turning, left"),
        "body_velocity": ("Speed, forward", "Speed, left", "Speed, up"),
        "body_rotation": ("Rolling to the right", "Tipping forward", "Turning left"),
        "gravity": ("Leaning forward", "Leaning left", "Upside down"),
        "height_error": ("Below the asked height",),
    }
    found = {}
    for sense, labels in named.items():
        if sense in robot.senses:
            found |= {f"{sense}.{i}": (sense, i, label) for i, label in enumerate(labels)}
    for sense, word in (("joint_positions", "angle"), ("joint_speeds", "speed")):
        if sense in robot.senses:
            for i, joint in enumerate(robot.joints):
                found[f"{sense}.{i}"] = (sense, i, f"{plain_name(robot, joint)}, {word}")
    for sensor, names in (sensors or {}).items():
        found |= {f"{sensor}.{i}": (sensor, i, f"{sensor}: {n}") for i, n in enumerate(names)}
    return found


def plain_name(robot: Robot, motor: str) -> str:
    """FR_hip_joint becomes "Front right hip"."""
    words = motor.removesuffix("_joint").split("_")
    for limb, motors in robot.limbs.items():
        if motor in motors:
            text = f"{limb} {words[-1]}" if len(motors) > 1 else limb
            return text[0].upper() + text[1:]
    return motor


def motor_choices(robot: Robot) -> dict[str, tuple[int, ...]]:
    """What a motor block can move: everything, one limb, one kind of joint, or one motor."""
    index = {m: i for i, m in enumerate(robot.motors)}
    found = {"All motors": tuple(index.values())}
    many = {limb: motors for limb, motors in robot.limbs.items() if len(motors) > 1}
    for limb, motors in many.items():
        found[limb[0].upper() + limb[1:]] = tuple(index[m] for m in motors)
    if many:
        for part in dict.fromkeys(m.split("_")[1] for m in robot.motors if "_" in m):
            found[f"All {part}{'s' if part != 'calf' else ''}".replace("calf", "calves")] = tuple(
                i for m, i in index.items() if m.split("_")[1] == part
            )
    return found | {plain_name(robot, m): (i,) for m, i in index.items()}


def _checked(
    graph: dict[str, Any], robot: Robot, sensors
) -> tuple[dict[str, dict], dict[tuple[str, str], list[str]]]:
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list):
        raise BlockError("This isn't a block drawing.")
    if len(graph["nodes"]) > 200:
        raise BlockError("A drawing can have 200 blocks at most.")
    senses, motors, nodes = sense_choices(robot, sensors), motor_choices(robot), {}
    for node in graph["nodes"]:
        id, kind = str(node.get("id")), node.get("kind")
        if kind not in BLOCKS:
            raise BlockError(f"There is no block called {kind!r}.", id)
        block, given = BLOCKS[kind], node.get("settings") or {}
        if id in nodes:
            raise BlockError(f"Two blocks are both called {id!r}.", id)
        if block.only and block.only != robot.kind:
            raise BlockError(f"The {block.label} block only fits machines with {block.only}.", id)
        settings = {}
        for s in block.settings:
            value = given.get(s.name, s.default)
            if s.choices:
                if value not in (senses if s.choices == "senses" else motors):
                    raise BlockError(f"Choose a {s.choices[:-1]} in the {block.label} block.", id)
            elif (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not s.low <= value <= s.high
            ):
                raise BlockError(
                    f"{s.label} in the {block.label} block must be from {s.low:g} to {s.high:g}.",
                    id,
                )
            settings[s.name] = value
        nodes[id] = {"kind": kind, **settings}
    links: dict[tuple[str, str], list[str]] = {}
    for link in graph.get("links") or []:
        start, end, port = str(link.get("from")), str(link.get("to")), link.get("port")
        if start not in nodes or end not in nodes:
            raise BlockError("A link starts or ends at a block that is gone.")
        if not BLOCKS[nodes[start]["kind"]].output:
            raise BlockError("Nothing can come out of this block.", start)
        if port not in dict(BLOCKS[nodes[end]["kind"]].ports):
            raise BlockError("A link ends at an input that doesn't exist.", end)
        links.setdefault((end, port), []).append(start)
    return nodes, links


def ordered(nodes: dict[str, dict], links: dict[tuple[str, str], list[str]]) -> list[str]:
    """Blocks in an order where every signal exists before it is used."""
    before = {
        id: {s for (end, _), starts in links.items() if end == id for s in starts} for id in nodes
    }
    done: list[str] = []
    while len(done) < len(nodes):
        ready = [id for id in nodes if id not in done and before[id] <= set(done)]
        if not ready:
            stuck = next(id for id in nodes if id not in done)
            raise BlockError(
                "These blocks feed each other in a circle. Remove one of the links.", stuck
            )
        done += ready
    return done


def compile_blocks(
    graph: dict[str, Any], robot_id: str, sensors: dict[str, tuple[str, ...]] | None = None
) -> str:
    """Write the drawing as Python. `sensors` gives the names of the numbers of each sensor of yours."""
    robot = load_robot(robot_id)
    nodes, links = _checked(graph, robot, sensors)
    order = ordered(nodes, links)
    senses, motors = sense_choices(robot, sensors), motor_choices(robot)
    name = {id: f"{nodes[id]['kind']}_{i + 1}" for i, id in enumerate(order)}
    memory: list[tuple[str, str]] = []
    lines: list[str] = []

    def wired(id: str, port: str) -> str:
        return " + ".join(name[s] for s in links.get((id, port), [])) or "zero"

    def product(id: str, port: str) -> str:
        text = wired(id, port)
        return f"({text})" if " + " in text else text

    for id in order:
        n, me = nodes[id], name[id]
        kind = n["kind"]
        if kind == "sense":
            sense, i, label = senses[n["sense"]]
            lines.append(f'{me} = senses["{sense}"][:, {i}]  # {label}')
        elif kind == "number":
            lines.append(f"{me} = zero + {n['value']}")
        elif kind == "rhythm":
            memory.append((me, "n"))
            lines += [
                f'{me} = torch.sin(2 * math.pi * (memory["{me}"] + {n["shift"]}))  # {n["speed"]} times a second',
                f'memory["{me}"] = (memory["{me}"] + {n["speed"]} * STEP) % 1',
            ]
        elif kind == "gain":
            plus = f" + {n['plus']}" if n["plus"] else ""
            lines.append(f"{me} = {product(id, 'in')} * {n['times']}{plus}")
        elif kind == "product":
            lines.append(f"{me} = {product(id, 'a')} * {product(id, 'b')}")
        elif kind == "limit":
            if n["low"] > n["high"]:
                raise BlockError("In the Limit block, Lowest must not be more than Highest.", id)
            lines.append(f"{me} = ({wired(id, 'in')}).clamp({n['low']}, {n['high']})")
        elif kind == "compare":
            lines.append(f"{me} = ({wired(id, 'in')} > {n['than']}).float()  # 1 for yes, 0 for no")
        elif kind == "choose":
            lines.append(
                f"{me} = torch.where({wired(id, 'test')} > 0.5, {wired(id, 'yes')}, {wired(id, 'no')})"
            )
        elif kind == "smooth":
            memory.append((me, "n"))
            share = round(min(STEP / n["seconds"], 1.0), 6)
            lines += [
                f'{me} = memory["{me}"] + {share} * ({wired(id, "in")} - memory["{me}"])  # follow slowly',
                f'memory["{me}"] = {me}',
            ]
        elif kind == "total":
            memory.append((me, "n"))
            lines += [
                f'{me} = (memory["{me}"] + STEP * ({wired(id, "in")})).clamp({-n["limit"]}, {n["limit"]})',
                f'memory["{me}"] = {me}',
            ]
        elif kind == "motor":
            which = list(motors[n["motors"]])
            lines.append(
                f"action[:, {which}] += ({product(id, 'in')} * {n['times']})[:, None]  # {n['motors']}"
            )
        elif kind == "trot":
            memory.append((me, "n"))
            lines += _trot(
                robot, me, n, wired(id, "forward"), wired(id, "side"), wired(id, "turn"), id
            )
        elif kind == "drive":
            lines += _drive(robot, n, wired(id, "forward"), wired(id, "turn"))
        elif kind == "fly":
            lines += _fly(robot, n, *(wired(id, p) for p in ("forward", "side", "turn", "height")))
    if not any(not BLOCKS[n["kind"]].output for n in nodes.values()):
        raise BlockError("Nothing moves yet. Add a Move motors block and connect something to it.")

    out = [
        '"""Made from blocks. Changing this code does not change the blocks."""',
        "import math",
        "",
        "import torch",
        "",
    ]
    out += [f"STEP = {STEP}  # seconds between decisions", "", ""]
    if memory:
        out += ["def init_memory(n, device):", "    return {"]
        out += [f'        "{key}": torch.zeros({shape}, device=device),' for key, shape in memory]
        out += ["    }", "", ""]
    out += [
        "def act_all(senses, memory):",
        '    zero = torch.zeros_like(senses["gravity"][:, 0])  # one number for each robot',
        f"    action = torch.zeros(len(zero), {len(robot.motors)}, device=zero.device)  # one for each motor",
        *(f"    {line}" if line else "" for line in lines),
        "    return action",
    ]
    return "\n".join(out) + "\n"


# How a step moves each joint, in radians. Tuned once by trying many values; see docs/DESIGN.md.
TROT = {
    "stride": 0.93, "lift_thigh": 0.23, "lift_calf": 0.58, "side": 0.5, "turn": 0.58,
    "push": -0.26, "trim": -0.03, "lead": -0.65, "drift": 0.03,
}  # fmt: skip


def _trot(robot: Robot, me: str, n: dict, forward: str, side: str, turn: str, id: str) -> list[str]:
    legs = [("FR", 0.0, -1), ("FL", 0.5, 1), ("RR", 0.5, -1), ("RL", 0.0, 1)]
    index = {m: i for i, m in enumerate(robot.motors)}
    if any(
        f"{leg}_{part}_joint" not in index
        for leg, _, _ in legs
        for part in ("hip", "thigh", "calf")
    ):
        raise BlockError("The Trot block only fits a four-legged machine built like the Go1.", id)
    column = {
        p: [index[f"{leg}_{p}_joint"] for leg, _, _ in legs] for p in ("hip", "thigh", "calf")
    }
    scale = {p: round(float(robot.action_scale[c[0]]), 5) for p, c in column.items()}
    t = TROT
    return [
        "",
        f"# Trot, {n['speed']} steps a second. Legs in order: front right, front left, rear right, rear left",
        f"forward, side, turn = {forward}, {side}, {turn}",
        "moving = ((forward.abs() + side.abs() + turn.abs()) * 10).clamp(0, 1)[:, None]  # 0 means stand still",
        f'part = (memory["{me}"][:, None] + torch.tensor([0.0, 0.5, 0.5, 0.0], device=zero.device)) % 1',
        f'memory["{me}"] = (memory["{me}"] + {n["speed"]} * STEP) % 1',
        "wave = 2 * math.pi * part",
        f"lift = torch.sin(wave + {t['lead']}).clamp(min=0) * moving  # about half of each step is in the air",
        "press = -torch.sin(wave).clamp(max=0) * moving  # the second half carries the body",
        "swing = -torch.cos(wave)  # from behind (-1) to in front (1)",
        "left = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=zero.device)",
        "front = torch.tensor([1.0, 1.0, -1.0, -1.0], device=zero.device)",
        f"reach = {n['stride']} * (forward[:, None] * {t['stride']} + {t['drift']} - left * turn[:, None] * {t['turn']} / 2)",
        "reach = reach.clamp(-0.6, 0.6) * moving",
        f"across = {n['stride']} * (side[:, None] * {t['side']} + front * turn[:, None] * {t['turn']} / 2)",
        "across = across.clamp(-0.4, 0.4)",
        f"action[:, {column['hip']}] += across * swing / {scale['hip']}",
        f"back = -reach * swing + {n['lift']} * {t['lift_thigh']} * lift - {t['push'] / 2:.3g} * press",
        f"action[:, {column['thigh']}] += (back + {t['trim']} * moving) / {scale['thigh']}",
        f"action[:, {column['calf']}] += ({t['push']} * press - {n['lift']} * {t['lift_calf']} * lift) / {scale['calf']}",
        "",
    ]


def _places(robot: Robot) -> list[tuple[float, float, float, float]]:
    """For each motor: how far forward and left it is, its wheel radius, and which way it twists the body."""
    model = robot.build_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    found = {}
    for a in range(model.nu):
        target = model.actuator_trnid[a, 0]
        name = robot.motors[robot.actuator_order(model)[a]]
        if robot.kind == "rotors":
            place, radius = data.site_xpos[target], 0.0
        else:
            body = model.jnt_bodyid[target]
            place = data.xpos[body]
            radius = max(
                model.geom_size[g][0] for g in range(model.ngeom) if model.geom_bodyid[g] == body
            )
        found[name] = (*(place - data.xpos[1])[:2], radius, model.actuator_gear[a][5])
    return [tuple(float(x) for x in found[m]) for m in robot.motors]


def _row(values) -> str:
    return "torch.tensor([" + ", ".join(f"{v:.3g}" for v in values) + "], device=zero.device)"


def _drive(robot: Robot, n: dict, forward: str, turn: str) -> list[str]:
    places = _places(robot)
    radius, half = places[0][2], sum(abs(p[1]) for p in places) / len(places)
    motors = ", ".join(plain_name(robot, m).lower() for m in robot.motors)
    return [
        "",
        f"# Drive. Wheels in order: {motors}",
        f"forward, turn = {forward}, {turn}",
        f"side = {_row([math.copysign(1, p[1]) for p in places])}  # 1 is left, -1 is right",
        f"ground_speed = forward[:, None] - side * turn[:, None] * {half:.3g} * {n['grip']}",
        f"action += ground_speed / {radius:.3g} / {robot.action_scale[0]:.3g}  # wheel radius, motor scale",
        "",
    ]


def _fly(robot: Robot, n: dict, forward: str, side: str, turn: str, height: str) -> list[str]:
    places, k = _places(robot), n["strength"]
    far = max(max(abs(p[0]), abs(p[1])) for p in places)
    return [
        "",
        "# Fly. Compare what is asked with what is felt, then share the push between the rotors",
        f"forward, side, turn, climb = {forward}, {side}, {turn}, {height}",
        'velocity, spin, down = senses["body_velocity"], senses["body_rotation"], senses["gravity"]',
        f"lean_forward = ({0.2 * n['lean']:.3g} * (forward - velocity[:, 0])).clamp(-0.3, 0.3)",
        f"lean_left = ({0.2 * n['lean']:.3g} * (side - velocity[:, 1])).clamp(-0.3, 0.3)",
        f"lift = {k} * (3.0 * climb.clamp(-0.5, 0.5) - 2.0 * velocity[:, 2])",
        f"pitch = {k} * (1.5 * (down[:, 0] - lean_forward) + 0.3 * spin[:, 1])",
        f"roll = {k} * (1.5 * (down[:, 1] - lean_left) - 0.3 * spin[:, 0])",
        f"yaw = {k} * 1.0 * (turn - spin[:, 2])",
        f"front = {_row([p[0] / far for p in places])}",
        f"left = {_row([p[1] / far for p in places])}",
        f"twist = {_row([math.copysign(1, p[3]) if p[3] else 0 for p in places])}",
        "action += lift[:, None] + front * pitch[:, None] + left * roll[:, None] + twist * yaw[:, None]",
        "",
    ]


def _wire(kind: str, ports: dict[str, str]) -> dict[str, Any]:
    nodes = [
        {
            "id": f"b{i + 1}",
            "kind": "sense",
            "settings": {"sense": sense},
            "x": 40,
            "y": 40 + 110 * i,
        }
        for i, sense in enumerate(ports.values())
    ]
    nodes.append({"id": "move", "kind": kind, "settings": {}, "x": 380, "y": 90})
    return {
        "nodes": nodes,
        "links": [{"from": f"b{i + 1}", "to": "move", "port": p} for i, p in enumerate(ports)],
    }


def starter(robot_id: str) -> dict[str, Any]:
    """A small drawing that already works, to change step by step."""
    robot = load_robot(robot_id)
    if robot.kind == "rotors":
        senses = {
            "forward": "command.0",
            "side": "command.1",
            "turn": "command.2",
            "height": "height_error.0",
        }
        return _wire("fly", senses)
    if robot.kind == "wheels":
        return _wire("drive", {"forward": "command.0", "turn": "command.2"})
    try:
        graph = _wire("trot", {"forward": "command.0", "side": "command.1", "turn": "command.2"})
        compile_blocks(graph, robot_id)
        return graph
    except BlockError:
        first = next(iter(motor_choices(robot)))
        return {
            "nodes": [
                {
                    "id": "b1",
                    "kind": "rhythm",
                    "settings": {"speed": 1.0, "shift": 0.0},
                    "x": 40,
                    "y": 60,
                },
                {
                    "id": "b2",
                    "kind": "motor",
                    "settings": {"motors": first, "times": 0.3},
                    "x": 380,
                    "y": 60,
                },
            ],
            "links": [{"from": "b1", "to": "b2", "port": "in"}],
        }
