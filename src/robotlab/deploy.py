"""Pack a brain, its machine's numbers and its training data, for use outside this app.

The pack is driven through the simulator before it is handed over. Nothing here has been tried on real
hardware, and the pack says so.
"""

import importlib.util
import math
import shutil
import sys
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .designs import design_code, read_design
from .evaluate import start_for, suite_for
from .flag import REACHED
from .learned import STEP, STRONGEST, read_brain
from .library import open_brain
from .physics import physics_hash
from .robots import load_robot
from .robots.base import PREFIX, Robot
from .runs import EXAMPLES, as_csv, load_config, read_rows, write_json
from .simulation import Simulation
from .worlds import EMPTY, World

FLAG = (3.0, 0.5)  # where it stands when a brain that goes to a flag is tried out
OUTSIDE = Path(__file__).parent / "examples" / "robot"  # files that work without this app
MEANINGS = {
    "body_velocity": "speed of the body in m/s: forward, left, up. Real machines can only estimate it",
    "body_rotation": "turning speed in rad/s: roll, pitch, yaw",
    "gravity": "which way is down as the body feels it. Upright is (0, 0, -1)",
    "joint_positions": "radians away from the resting pose, in joint order",
    "joint_speeds": "radians a second, in joint order",
    "last_action": "the previous action, before offset and scale",
    "command": "asked speed: forward m/s, left m/s, turning left rad/s",
    "height_error": "asked height minus height, in metres",
    "flag": "where the flag is: ahead, left (a direction of length 1), and its distance in tens of metres, 1 at most",
    "feelers": "the 16 distances around it, divided by 4",
    "memory": "the senses in `memory`, for that many past decisions, newest first. Zeros at the start",
    "rhythm": "sine and cosine of a clock",
    "instinct": "what the instinct wants to do",
}


def motors_of(robot: Robot) -> list[dict[str, Any]]:
    """What each motor's number means, read from the physics model."""
    model, found = robot.build_model(), {}
    for i, m in enumerate(robot.actuator_order(model)):
        stiffness, damping = -model.actuator_biasprm[i, 1], -model.actuator_biasprm[i, 2]
        effort = model.actuator_forcerange[i, 1] if model.actuator_forcelimited[i] else None
        low, high = model.actuator_ctrlrange[i] if model.actuator_ctrllimited[i] else (None, None)
        joint = model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
        kind = "angle" if stiffness else "speed" if damping else "force"
        if kind == "angle" and joint:
            j = model.actuator_trnid[i, 0]
            reach = effort / stiffness if effort else 0.0  # further away changes nothing
            if model.jnt_limited[j]:
                low, high = model.jnt_range[j] + [-reach, reach]
        offset = robot.standing_pose if robot.action_offset is None else robot.action_offset
        found[m] = {
            "name": robot.motors[m],
            "command": kind,
            "unit": {"angle": "rad", "speed": "rad/s", "force": "N or Nm"}[kind],
            "offset": float(offset[m]),
            "scale": float(robot.action_scale[m]),
            "lowest": None if low is None else float(low),
            "highest": None if high is None else float(high),
            "stiffness": float(stiffness),
            "damping": float(damping),
            "most_effort": None if effort is None else float(effort),
        }
    return [found[m] for m in range(len(robot.motors))]


def _describe(robot: Robot, senses: dict[str, int], extras: dict[str, Any]) -> dict[str, Any]:
    model = robot.build_model()
    joints = []
    for name, rest in zip(robot.joints, robot.standing_pose, strict=True):
        j = model.joint(PREFIX + name)
        low, high = j.range if model.jnt_limited[j.id] else (None, None)
        joints.append(
            {"name": name, "rest": float(rest), "lowest": low and float(low), "highest": high and float(high)}
        )  # fmt: skip
    return {
        "format": "robotlab/deploy",
        "format_version": 1,
        "robot": robot.id,
        "robot_name": robot.name,
        "kind": robot.kind,
        "physics": physics_hash(model),
        "seconds_per_decision": STEP,
        "motors": motors_of(robot),
        "joints": joints,
        "senses": senses,
        "robot_senses": [*robot.senses, *extras.get("sensors", {})],
        "meanings": {n: MEANINGS.get(n, "your own sensor") for n in senses},
        "rhythm": extras.get("rhythm", 0),
        "memory": extras.get("memory") or {"moments": 0, "senses": {}},
        "angles": [i for i, j in enumerate(robot.joints) if j in robot.angles],
        "flag": None,
        "correction": extras.get("scale", 0.5),
        "strongest_action": STRONGEST,
        "network": True,
        "instinct": "",
        "sensors": {},
        "safety": {
            "most_tilt": 45,
            "oldest_measurement": 0.1,
            "start_seconds": 3.0,
            "speed_up_seconds": 1.0,
            "command_limits": [float(x) for x in robot.steer_limits],
        },
    }


def _write_network(contents: dict[str, Any], folder: Path) -> None:
    arrays = {"mean": contents["mean"][0].numpy(), "spread": contents["spread"][0].numpy()}
    for i, layer in enumerate(contents["layers"]):
        arrays |= {f"weight{i}": layer["weight"].numpy(), f"bias{i}": layer["bias"].numpy()}
    np.savez(folder / "policy.npz", layers=len(contents["layers"]), **arrays)
    (folder / "policy.onnx").write_bytes(onnx_model(contents).SerializeToString())


def onnx_model(contents: dict[str, Any]):
    """The same network as a standard ONNX graph, from raw senses to output."""
    from onnx import TensorProto, checker, helper, numpy_helper

    nodes, constants = [], []

    def constant(name: str, value) -> str:
        constants.append(numpy_helper.from_array(np.asarray(value, dtype=np.float32), name))
        return name

    nodes.append(
        helper.make_node("Sub", ["senses", constant("mean", contents["mean"])], ["centred"])
    )
    nodes.append(
        helper.make_node("Div", ["centred", constant("spread", contents["spread"])], ["h0"])
    )
    last = len(contents["layers"]) - 1
    for i, layer in enumerate(contents["layers"]):
        w, b = constant(f"w{i}", layer["weight"]), constant(f"b{i}", layer["bias"])
        out = "output" if i == last else f"g{i}"
        nodes.append(helper.make_node("Gemm", [f"h{i}", w, b], [out], transB=1))
        if i < last:
            nodes.append(helper.make_node("Elu", [out], [f"h{i + 1}"], alpha=1.0))
    inputs, outputs = contents["mean"].shape[1], contents["layers"][-1]["bias"].shape[0]
    graph = helper.make_graph(
        nodes,
        "brain",
        [helper.make_tensor_value_info("senses", TensorProto.FLOAT, ["robots", inputs])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["robots", outputs])],
        constants,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    checker.check_model(model)
    return model


def _write_code(
    instinct: dict[str, Any], sensors: dict[str, str], about: dict, folder: Path
) -> None:
    if instinct:
        (folder / "instinct.py").write_text(instinct["code"], encoding="utf8")
        about["instinct"] = "instinct.py"
        sensors = sensors | instinct.get("sensors", {})
    for i, (name, text) in enumerate(sensors.items()):
        (folder / f"sensor{i}.py").write_text(text, encoding="utf8")
        about["sensors"][name] = f"sensor{i}.py"
    about["robot_senses"] = [n for n in about["robot_senses"] if n not in sensors] + list(sensors)


def _write_training(run: Path, folder: Path) -> bool:
    """Every number the run logged, as tables that open anywhere."""
    rows = read_rows(run / "metrics.jsonl")
    if not rows:
        return False
    for name in ("config.json", "manifest.json"):
        if (run / name).exists():
            shutil.copyfile(run / name, folder / name)
    for name, table in (("training.csv", rows), ("tests.csv", read_rows(run / "tests.jsonl"))):
        if table:
            (folder / name).write_text(as_csv(table), encoding="utf8", newline="")
    return True


def _place(brain) -> World:
    return World(flag=FLAG) if getattr(brain, "seeks_flag", False) else EMPTY


def record_experience(
    brain, robot: str, folder: Path, episodes: int = 8, seconds: float = 8
) -> int:
    """Let the finished brain drive with changing orders, and keep all it felt and did."""
    sim, rng = Simulation(robot, brain, _place(brain)), np.random.default_rng(0)
    limits, rows = np.array(sim.robot.steer_limits), {}
    for episode in range(episodes):
        sim.reset(start_for(suite_for(robot), episode, len(sim.robot.joints)))
        for i in range(round(seconds / STEP)):
            if i % 100 == 0:
                sim.command = tuple(rng.uniform(-limits, limits))
            if sim.seeks and (i % 100 == 0 or np.linalg.norm(sim.to_flag()) < REACHED):
                around, far = rng.uniform(-math.pi, math.pi), rng.uniform(1, 8)
                x, y = sim.data.xpos[sim.trunk, :2]
                there = (float(x + far * math.cos(around)), float(y + far * math.sin(around)))
                sim.world = replace(sim.world, flag=there)
            felt = {k: v[0].numpy() for k, v in sim.observe().items()}
            sim.step()
            row = felt | {
                "episode": episode,
                "time": i * STEP,
                "action": sim._last_action,
                "motor_command": sim.robot.action_to_targets(sim._last_action),
                "body_position": sim.data.xpos[sim.trunk].copy(),
                "fallen": sim.status().fallen,
            }
            for name, value in row.items():
                rows.setdefault(name, []).append(np.asarray(value))
            if row["fallen"]:
                break
    np.savez_compressed(folder / "experience.npz", **{k: np.stack(v) for k, v in rows.items()})
    return len(rows["time"])


class SimulatedRobot:
    """Pretends to be hardware, so the exported controller can be tried before a real machine is."""

    def __init__(self, robot: str, trial: int = 0, world: World = EMPTY):
        self.sim = Simulation(robot, open_brain(None, robot), world)
        self.sim.reset(start_for(suite_for(robot), trial, len(self.sim.robot.joints)))
        self.speeds: list[float] = []
        self.stopped, self.time = False, 0.0
        self._held = self.sim.data.qpos[:7].copy()

    def read(self) -> dict:
        sim, d = self.sim, self.sim.data
        # A phone-sized set of measurements: nothing here that isn't in the list in run_on_robot.py
        return {
            "gravity": -d.xmat[sim.trunk].reshape(3, 3)[2],
            "body_rotation": d.sensor(PREFIX + "imu_ang_vel").data.copy(),
            "joint_positions": d.qpos[sim._qpos].copy(),
            "joint_speeds": d.qvel[sim._qvel].copy(),
            "body_velocity": d.sensor(PREFIX + "imu_lin_vel").data.copy(),
            "height": float(d.xpos[sim.trunk, 2]),
            "distances": sim.distances(),
            "feet_down": np.array(sim.ground_contact().feet, dtype=float),
            "body_position": d.xpos[sim.trunk].copy(),
            "age": 0.0,
        } | ({"flag": sim.to_flag()} if sim.world.flag else {})

    def send(self, commands: np.ndarray, strength: float) -> None:
        sim = self.sim
        for limb in sim.robot.limbs if strength < 1 or self.time < 4 else ():
            sim.set_strength(limb, strength)
        sim.data.ctrl[:] = sim.robot.targets_to_ctrl(commands)
        mujoco.mj_step(sim.model, sim.data, sim.robot.substeps)
        if strength < 1:  # someone holds it up until the brain takes over, as the README asks
            sim.data.qpos[:7], sim.data.qvel[:6] = self._held, 0
        sim.refresh()
        self.speeds.append(float(sim.body_velocity()[0]))

    def stop(self) -> None:
        self.stopped = True

    def stop_pressed(self) -> bool:
        return False

    # It is its own clock, so a test doesn't have to wait
    def sleep(self, seconds: float) -> None:
        self.time += seconds

    def monotonic(self) -> float:
        return self.time


def load_script(folder: Path, name: str = "run_on_robot"):
    """Import a script of a pack, with its own neighbour brain.py and no other."""
    spec = importlib.util.spec_from_file_location(name, Path(folder) / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.pop("brain", None)
    sys.path.insert(0, str(folder))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(folder))
        sys.modules.pop("brain", None)
    return module


def drive(folder: Path, robot: str, trials: int = 3, forward: float = 0.5) -> dict[str, Any]:
    """Drive the simulated machine with the exported controller, exactly as a real one would be."""
    controller = load_script(folder)
    ends, speeds, fell = [], [], 0
    goal = controller.Brain(folder).about["flag"]
    world = World(flag=tuple(goal["place"])) if goal else EMPTY
    for trial in range(trials):
        machine = SimulatedRobot(robot, trial, world)
        ends.append(
            controller.run(
                machine,
                controller.Brain(folder),
                (forward, 0, 0),
                20.0 if goal else 10.0,
                clock=machine,
            )
        )
        speeds.append(float(np.mean(machine.speeds[-400:])))
        fell += machine.sim.status().fallen
    if goal:
        arrived = all(e == "It reached the flag." for e in ends)
        return {"trials": trials, "ended": ends, "worked": arrived and not fell}
    good = all(e == "Finished." for e in ends) and not fell
    return {
        "trials": trials,
        "asked_speed": forward,
        "speeds": [round(s, 3) for s in speeds],
        "ended": ends,
        "worked": bool(good and max(abs(s - forward) for s in speeds) <= 0.15),
    }


def run_of(path: Path) -> Path | None:
    """The training run a brain file came from. The pre-trained dog's comes with the app."""
    for run in path.parents[:2]:
        if (run / "metrics.jsonl").exists():
            return run
    for run in EXAMPLES.iterdir():
        config = load_config(run)
        if not config.start_from and path == load_robot(config.robot).pretrained_path:
            return run
    return None


def write_brain(path: Path, robot: str, folder: Path) -> dict[str, Any]:
    """The brain as files that work without this app. Runs none of its code."""
    machine = load_robot(robot)
    if path.suffix == ".json":
        design = read_design(path)
        about = _describe(machine, dict(machine.senses), {})
        about["network"] = False
        code = {"code": design_code(design), "sensors": design["sensors"]}
        _write_code(code, {}, about, folder)
        about["trained"] = "Nothing was trained. This brain was designed by hand."
    else:
        contents = read_brain(path)
        extras = contents.get("extras") or {}
        about = _describe(machine, contents["senses"], extras)
        _write_network(contents, folder)
        _write_code(extras.get("instinct") or {}, extras.get("sensors") or {}, about, folder)
        about["trained"] = contents["info"]
        if contents["info"].get("task") == "flag":
            about["flag"] = {"reached": REACHED, "place": list(FLAG)}
    shutil.copyfile(OUTSIDE / "brain.py", folder / "brain.py")
    write_json(folder / "deploy.json", about)
    return about


def deploy(path: str | Path, robot: str, out: str | Path) -> dict[str, Any]:
    """Write the pack as a zip file and return its description. Runs the brain's own code, if it has any."""
    path, out = Path(path), Path(out)
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp) / f"{path.stem}-for-{robot}"
        folder.mkdir()
        about = write_brain(path, robot, folder)
        shutil.copyfile(OUTSIDE / "run_on_robot.py", folder / "run_on_robot.py")
        run = run_of(path)
        about["has_training_data"] = bool(run and _write_training(run, folder))
        about["experience_rows"] = record_experience(open_brain(path, robot), robot, folder)
        write_json(folder / "deploy.json", about)
        about["checked_in_simulation"] = drive(folder, robot)
        write_json(folder / "deploy.json", about)
        (folder / "README.md").write_text(_readme(about), encoding="utf8")
        shutil.rmtree(folder / "__pycache__", ignore_errors=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for file in sorted(folder.iterdir()):
                z.write(file, f"{folder.name}/{file.name}")
    return about


def _readme(a: dict[str, Any]) -> str:
    c = a["checked_in_simulation"]
    result = (
        f"It worked: it reached a flag {math.hypot(*a['flag']['place']):.1f} metres away in {c['trials']} of {c['trials']} runs."
        if a["flag"] and c["worked"]
        else f"**It did NOT pass.** Endings: {'; '.join(c['ended'])}. Don't put this on a real machine."
        if a["flag"]
        else f"It worked: {c['trials']} of {c['trials']} runs finished, at {np.mean(c['speeds']):.2f} m/s when asked for {c['asked_speed']}."
        if c["worked"]
        else f"**It did NOT pass.** Speeds {c['speeds']} m/s when asked for {c['asked_speed']}; endings: {'; '.join(c['ended'])}. Don't put this on a real machine."
    )
    uses_speed = "body_velocity" in (a["senses"] if a["network"] else a["robot_senses"])
    hard = []
    if uses_speed:
        hard.append(
            "**This brain feels its exact speed, which real machines can't measure directly.** Unless you have a good "
            'estimate, train again with "Only senses a real robot has" switched on, and export that.'
        )
    if a["flag"]:
        hard.append(
            "**It goes to a flag by itself.** Your `read()` must give `flag`, how many metres ahead and to the left the flag "
            "is, and `distances`, from a range finder. `--forward` does nothing. It practised one course, so expect it to do "
            "worse anywhere else."
        )
    if a["instinct"] or a["sensors"]:
        hard.append(
            "It contains Python code (`instinct.py`, `sensor*.py`) and needs PyTorch as well as numpy. Your `read()` must "
            "also give every measurement your sensors use, such as `distances`."
        )
    if a["kind"] == "rotors":
        hard.append(
            "Its commands are rotor forces in newtons. Flight controllers want something else, so you must measure how "
            "your motors turn a signal into force. Air drag and motor delay weren't simulated. Fly it tethered, away from people."
        )
    if a["kind"] == "wheels" or a["robot"] in ("rover", "drone"):
        hard.append(
            "The model is a made-up machine. Yours will have other weights and sizes: change the model and train again first."
        )
    training = (
        "- `training.csv`, `tests.csv`: every number logged in training, and every test of a saved brain\n"
        "- `config.json`, `manifest.json`: the settings and versions, to repeat the training\n"
        if a["has_training_data"]
        else "- There is no training data here, because this brain wasn't trained in your app.\n"
    )
    network = (
        "- `policy.onnx`: the network, from raw senses to output, for other software\n- `policy.npz`: the same numbers, for `brain.py`\n"
        if a["network"]
        else ""
    )
    hold = (
        "hold it upright for the first 3 seconds, because the brain only takes over once the motors are stiff. Use "
        if a["kind"] == "legs"
        else ""
    )
    warnings = "\n".join(f"- {h}" for h in hard)
    return f"""# {a["robot_name"]} brain, for a real machine

**This has only ever been tried in a simulator.** A real machine can fall, break or hurt someone. You are responsible for
trying it safely.

Exported controller driving the simulated machine: {result}

## Before you start

{warnings or "- Nothing special about this brain."}
- Compare every number in `deploy.json` with your machine: motor order, directions, resting pose, stiffness and effort.
- Real motors are slower and weaker than simulated ones, and measurements arrive late. Expect it to work worse than in the app.

## Steps

1. Fill in the four functions of `MyRobot` in `run_on_robot.py` with your machine's own library.
2. Put the machine on a stand, legs or wheels in the air. Run `python run_on_robot.py --dry-run`. It sends nothing. Tilt the
   machine by hand, and check that the printed commands make sense.
3. Still on the stand, run it for real with `--seconds 5`.
4. On the ground: {hold}a tether, soft floor, nobody near, a stop button in someone's hand, and {"the flag close by" if a["flag"] else "`--forward 0.2`"}.

The program stops if the machine leans more than {a["safety"]["most_tilt"]} degrees, measurements are old or broken, or the computer can't
keep up. That is a help, not a guarantee. You need a stop button that works without any software.

## What is in here

- `run_on_robot.py`: a small controller, 50 decisions a second
- `brain.py`: the brain, as code you can read
- `deploy.json`: what each number means, in order, and what each motor does
{network}{training}- `experience.npz`: {a["experience_rows"]:,} decisions of the finished brain in the simulator: what it felt and what it did. Load with
  `numpy.load`. Useful for teaching another brain, or comparing with recordings of your real machine
"""
