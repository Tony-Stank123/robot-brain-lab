"""Turn a brain into a project that runs without this app: code to read, results, and a README to show.

"Show me the code" shows the same files. Nothing in the scripts is a simplified copy: the project's own
watch.py is run before it is handed over, and train.py builds the same settings as the app (see the tests).
"""

import shutil
import tempfile
import zipfile
from importlib import metadata
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import mujoco

from .deploy import OUTSIDE, load_script, run_of, write_brain
from .evaluate import FLAG_SUITE
from .learned import read_brain
from .physics import differences
from .robots import load_robot
from .robots.base import PREFIX, Robot
from .runs import (
    EXAMPLES,
    GOALS,
    STEPS_PER_ROUND,
    TrainConfig,
    as_csv,
    load_config,
    read_rows,
    write_json,
)

MADE_WITH = "Robot Brain Lab"
SLIDERS = {
    "obey": ("track_linear_velocity", "track_angular_velocity"),
    "smooth": ("action_rate_l2",),
    "high_steps": ("foot_clearance", "foot_swing_height"),
}


# The code


def needs_the_app(config: TrainConfig) -> str:
    """Why a run can't be repeated with the training library alone. Empty if it can."""
    if config.robot != "unitree_go1" and config.task != "flag":
        return "this machine is practised with a task that is part of the app"
    for used, what in (
        (config.task == "flag", "it looks for a flag"),
        (config.instinct, "it learned on top of an instinct"),
        (config.sensors, "it has sensors of your own"),
        (config.memory, "it has a memory"),
        (config.rhythm, "it feels a rhythm"),
        (config.world, "it practised among obstacles"),
        (config.injury, "it practised with an injury"),
        (config.start_from, "it carried on from an earlier brain"),
        (config.needs_beams, "its reward measures distances"),
    ):
        if used:
            return what
    return ""


def training_code(config: TrainConfig) -> str:
    """A script that trains with the same settings. With mjlab alone whenever that is possible."""
    if reason := needs_the_app(config):
        changed = {
            k: v
            for k, v in vars(config).items()
            if v != getattr(TrainConfig(robot=config.robot), k) or k in ("robot", "seed", "steps")
        }
        settings = "\n".join(f"        {k}={v!r}," for k, v in changed.items())
        return f'''"""Train this brain again, with the same settings.

This one needs {MADE_WITH}'s own engine, because {reason}.
Run it with the Python inside the app, or in the app's source folder.
"""

import robotlab.api as rl

if __name__ == "__main__":  # Windows starts training in a new program, which reads this file again
    config = rl.TrainConfig(
{settings}
    )
    print("Saved in", rl.train(config))
'''
    c, goals = config, config.goals
    lines = []
    for goal in GOALS:
        value = goals[goal.name]
        if goal.name not in SLIDERS or value == 1:
            continue
        now = value if goal.name == "obey" else min(value, 1)
        if now != 1:
            lines.append(f"    # {goal.plain}: {value:g} times the usual points")
            lines += [f'    env.rewards["{t}"].weight *= {now!r}' for t in SLIDERS[goal.name]]
    if goals["pushes"] != 1:
        lines += [
            f"    # Random shoves: {goals['pushes']:g} times as hard",
            '    shoves = env.events["push_robot"].params["velocity_range"]',
            f"    for axis, (low, high) in shoves.items():\n        shoves[axis] = (low * {goals['pushes']!r}, high * {goals['pushes']!r})",
        ]
    if c.real_senses:
        lines += [
            "    # A real robot can't feel its exact speed, so the brain must do without",
            '    del env.observations["actor"].terms["base_lin_vel"]',
        ]
    own = [f"own_{i + 1}" for i in range(len(c.rewards))]
    for name, file in zip(c.rewards, own, strict=True):
        key = "own_" + "".join(x if x.isalnum() else "_" for x in name)
        lines += [
            f"    # Your own reward, '{name}'",
            f'    env.rewards["{key}"] = RewardTermCfg(func=own_reward, weight={file}.WEIGHT, params={{"points": {file}.reward}})',
        ]
    if c.expert:
        lines.append("    # Numbers changed in the Lab")
        for path, value in c.expert.items():
            lines.append(f"    change(env, ppo, {path!r}, {value!r})")
    grow = {
        term: goals[goal]
        for goal in ("smooth", "high_steps")
        if goals[goal] > 1
        for term in SLIDERS[goal]
    }
    if grow:
        lines += [
            "    # Strong penalties from the start teach it to stand still, so these grow while it learns",
            '    env.curriculum["grow_penalties"] = CurriculumTermCfg(func=grow_penalties)',
        ]
    parts = [_TRAIN_HEAD]
    if own:
        parts[0] = parts[0].replace(
            "import torch\n", "import torch\n" + "".join(f"import {o}\n" for o in own)
        )
        parts[0] = parts[0].replace(
            "from mjlab.rl ",
            "from mjlab.managers.reward_manager import RewardTermCfg\nfrom mjlab.rl ",
        )
        parts.append(_OWN_REWARD)
    if c.expert:
        parts.append(_CHANGE)
    if grow:
        parts[0] = parts[0].replace(
            "from mjlab.rl ",
            "from mjlab.managers.curriculum_manager import CurriculumTermCfg\nfrom mjlab.rl ",
        )
        parts.append(_GROW.replace("{PENALTIES}", repr(grow)))
    body = "\n".join(lines) or "    # Nothing was changed: these are the standard settings"
    parts.append(
        _TRAIN_BODY.replace("ROBOTS", str(c.robots))
        .replace("SEED", str(c.seed))
        .replace("ROUNDS", str(c.rounds))
        .replace("SAVE_EVERY", str(c.save_every))
        .replace("    CHANGES", body)
    )
    return "\n\n".join(parts)


_TRAIN_HEAD = f'''"""Teach the robot to walk from nothing, with the same settings as in {MADE_WITH}.

    pip install -r requirements-training.txt      needs an NVIDIA graphics card
    python train.py                               saves the new brain in policy.npz
    python watch.py                               shows it

The method is PPO, a kind of reinforcement learning. Thousands of robots try things at the same time. Whatever
earned more points than expected is made a little more likely, over and over.
mjlab describes the practice, and RSL-RL does the learning. Both are used in robotics research.
"""

import dataclasses
import os
import sys
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")  # keep the numbers on this computer

import mjlab.tasks  # noqa: F401  (makes the tasks known)
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK = "Mjlab-Velocity-Flat-Unitree-Go1"
HERE = Path(__file__).parent'''

_OWN_REWARD = '''class World:
    """What your reward looks at. Every value has one row for each robot."""

    def __init__(self, env):
        robot, sensors = env.scene["robot"].data, env.scene.sensors
        self.body_position = robot.root_link_pos_w - env.scene.env_origins
        self.body_velocity = sensors["robot/imu_lin_vel"].data
        self.body_rotation = sensors["robot/imu_ang_vel"].data
        self.gravity = robot.projected_gravity_b
        self.joint_positions = robot.joint_pos - robot.default_joint_pos
        self.joint_speeds = robot.joint_vel
        self.feet_down = (sensors["feet_ground_contact"].data.found.reshape(env.num_envs, -1) > 0).float()
        self.command = env.command_manager.get_command("twist")[:, :3]
        self.action = env.action_manager.action


def own_reward(env, points):
    return points(World(env))'''

_CHANGE = '''def change(env, ppo, path: str, value) -> None:
    """Set one number deep inside the settings, such as "ppo.algorithm.gamma"."""
    first, *rest = path.split(".")
    holder = {"task": env, "ppo": ppo}[first]
    while rest:
        name = rest.pop(0)
        if isinstance(holder, dict):
            while name not in holder:  # some names have dots in them
                name += "." + rest.pop(0)
        if rest:
            holder = holder[name] if isinstance(holder, dict) else getattr(holder, name)
        elif isinstance(holder, dict):
            holder[name] = type(holder[name])(value)
        else:
            old = getattr(holder, name)
            setattr(holder, name, value if old is None else type(old)(value))'''

_GROW = """GROWS = {PENALTIES}  # penalty: how many times stronger at the end


def grow_penalties(env, env_ids) -> None:
    steps = env.common_step_counter * env.num_envs
    share = min(max((steps - 12_000_000) / 8_000_000, 0), 1)  # between 12 and 20 million steps
    for name, most in GROWS.items():
        if not hasattr(env, "_start_" + name):
            setattr(env, "_start_" + name, env.reward_manager.get_term_cfg(name).weight)
        weight = getattr(env, "_start_" + name) * (1 + (most - 1) * share)
        env.reward_manager.get_term_cfg(name).weight = weight"""

_TRAIN_BODY = '''def settings():
    """What it practises, and how it learns. Change something here, train again, and compare."""
    env, ppo = load_env_cfg(TASK), load_rl_cfg(TASK)
    env.scene.num_envs = ROBOTS  # robots practising at once. Lower this if memory runs out
    env.seed = ppo.seed = SEED
    ppo.max_iterations = ROUNDS  # rounds of practice
    ppo.num_steps_per_env = 24  # decisions each robot makes in a round
    ppo.save_interval = SAVE_EVERY
    ppo.upload_model = False
    CHANGES
    return env, ppo


def save_brain(runner) -> None:
    """Keep only the numbers that brain.py needs."""
    actor = {k: v.detach().cpu().numpy() for k, v in runner.alg.get_policy().state_dict().items()}
    layers = sorted((k for k in actor if k.startswith("mlp.") and k.endswith("weight")), key=lambda k: int(k.split(".")[1]))
    numbers = {"mean": actor["obs_normalizer._mean"][0], "spread": actor["obs_normalizer._std"][0] + 0.01}
    for i, name in enumerate(layers):
        numbers |= {f"weight{i}": actor[name], f"bias{i}": actor[name.replace("weight", "bias")]}
    np.savez(HERE / "policy.npz", layers=len(layers), **numbers)


def main(rounds: int | None = None) -> None:
    env_settings, ppo = settings()
    torch.manual_seed(ppo.seed)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_settings, device="cuda:0"))
    ppo_settings = dataclasses.asdict(ppo) | {"logger": "tensorboard"}
    runner = MjlabOnPolicyRunner(env, ppo_settings, str(HERE / "logs"), "cuda:0")
    runner.learn(rounds or ppo.max_iterations, init_at_random_ep_len=True)
    save_brain(runner)
    env.close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)  # python train.py 5 is a quick try
'''


def _own_files(config: TrainConfig | None) -> dict[str, str]:
    if config is None or needs_the_app(config):
        return {}
    return {f"own_{i + 1}.py": text for i, text in enumerate(config.rewards.values())}


ABOUT = {
    "train.py": "How it learned. The settings are the points it earned, and the rest starts the learning method.",
    "brain.py": "How it decides, 50 times a second.",
    "watch.py": "The loop around the brain: measure, decide, move the motors. It opens MuJoCo's own viewer.",
    "instinct.py": "The rules you built. Your nodes become exactly this code.",
}
ORDER = ("instinct.py", "train.py", "brain.py", "watch.py")


def _write_code(path: Path, robot: str, folder: Path) -> tuple[dict[str, Any], TrainConfig | None]:
    about = write_brain(path, robot, folder)
    machine, run = load_robot(robot), run_of(path)
    model = machine.build_model()
    about |= {
        "body": machine.trunk,
        "feet": list(machine.foot_geoms),
        "motor_order": machine.actuator_order(model).tolist(),
    }
    write_json(folder / "deploy.json", about)
    shutil.copyfile(OUTSIDE / "watch.py", folder / "watch.py")
    if machine.substeps != 4:
        file = folder / "watch.py"
        text = file.read_text("utf8").replace(
            "PHYSICS_STEPS = 4", f"PHYSICS_STEPS = {machine.substeps}"
        )
        file.write_text(text, encoding="utf8")
    config = load_config(run) if run and (run / "config.json").exists() else None
    if config:
        (folder / "train.py").write_text(training_code(config), encoding="utf8")
        for name, text in _own_files(config).items():
            (folder / name).write_text(text, encoding="utf8")
    return about, config


def code_files(path: str | Path, robot: str) -> list[dict[str, str]]:
    """Every readable file of a brain's project, most interesting first. Runs none of the brain's code."""
    path = Path(path)
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        about, config = _write_code(path, robot, folder)
        found = []
        names = sorted(
            (f.name for f in folder.glob("*.py")),
            key=lambda n: (ORDER.index(n) if n in ORDER else 9, n),
        )
        sensors = {file: name for name, file in about["sensors"].items()}
        rewards = {f"own_{i + 1}.py": n for i, n in enumerate(config.rewards if config else ())}
        for name in names:
            words = ABOUT.get(name, "")
            if name in sensors:
                words = f"Your own sensor, '{sensors[name]}'."
            if name in rewards:
                words = f"Your own reward, '{rewards[name]}'."
            if name == "brain.py" and about["network"]:
                words += f" {_size(path)}"
            found.append({"name": name, "about": words, "text": (folder / name).read_text("utf8")})
    return found


def _size(path: Path) -> str:
    layers = read_brain(path)["layers"]
    count = sum(x.numel() for layer in layers for x in layer.values())
    return f"The network has {len(layers)} layers and {count:,} numbers, all found by practice."


# The project


def write_model(machine: Robot, folder: Path) -> None:
    """The machine on an empty floor as one MuJoCo file, with exactly the app's physics."""
    folder.mkdir(parents=True, exist_ok=True)
    scene = mujoco.MjSpec()
    ground = scene.worldbody.add_body(name="terrain")
    ground.add_geom(
        name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.01], material="floor"
    )
    scene.add_texture(
        name="floor",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        width=300,
        height=300,
        rgb1=[0.12, 0.38, 0.33],
        rgb2=[0.15, 0.44, 0.38],
    )
    material = scene.add_material(name="floor", texrepeat=[2, 2], texuniform=True)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor"
    scene.worldbody.add_light(
        pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    )
    robot = machine.build_spec()
    source = Path(robot.modelfiledir or machine.folder) / (robot.meshdir or "")
    used = [m.file for m in robot.meshes if m.file]
    scene.attach(robot, prefix=PREFIX, frame=scene.worldbody.add_frame())
    machine.set_options(scene.option)
    pose = [0, 0, machine.standing_height, 1, 0, 0, 0]
    model = scene.compile()
    start = model.qpos0.copy()
    start[:7] = pose
    if machine.kind != "wheels":
        for joint, angle in zip(machine.joints, machine.standing_pose, strict=True):
            start[model.joint(PREFIX + joint).qposadr[0]] = angle
    scene.add_key(name="start", qpos=start.tolist())
    for mesh in scene.meshes:
        if mesh.file:
            mesh.file = Path(mesh.file).name
    scene.meshdir = "shapes"
    for file in used:
        (folder / "shapes").mkdir(exist_ok=True)
        shutil.copyfile(source / file, folder / "shapes" / Path(file).name)
    (folder / "robot.xml").write_text(scene.to_xml(), encoding="utf8")
    for name in ("LICENSE", "NOTICE.md"):
        if (machine.folder / name).exists():
            shutil.copyfile(machine.folder / name, folder / name)
    made = mujoco.MjModel.from_xml_path(str(folder / "robot.xml"))
    # The file keeps six digits of every number, so it can't be equal to the last bit
    if wrong := differences(made, machine.build_model(), rtol=1e-5, atol=1e-7):
        raise RuntimeError(f"The exported model doesn't have the same physics: {wrong[0]}")


def make_project(
    path: str | Path,
    robot: str,
    out: str | Path,
    title: str = "My robot brain",
    picture: bytes = b"",
    torture: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the project as a zip file. Runs the brain's own code, if it has any, to check the result."""
    path, out, machine = Path(path), Path(out), load_robot(robot)
    with tempfile.TemporaryDirectory() as temp:
        name = "".join(c if c.isalnum() else "-" for c in title.lower()).strip("-") or "robot-brain"
        folder = Path(temp) / name
        folder.mkdir()
        about, config = _write_code(path, robot, folder)
        write_model(machine, folder / "robot")
        seconds = 20.0 if about["flag"] else 10.0
        speed, up, reached = load_script(folder, "watch").walk((0.5, 0.0, 0.0), seconds, folder)
        checked = {"asked": 0.5, "speed": round(speed, 2), "stayed_up": up, "reached": reached}

        results = folder / "results"
        results.mkdir()
        run = run_of(path)
        given = path == machine.pretrained_path or bool(run and run.parent == EXAMPLES)
        tests = read_rows(run / "tests.jsonl") if run else []
        if run:
            for file in ("config.json", "manifest.json"):
                if (run / file).exists():
                    shutil.copyfile(run / file, results / file)
            for file, rows in (
                ("training.csv", read_rows(run / "metrics.jsonl")),
                ("tests.csv", tests),
            ):
                if rows:
                    (results / file).write_text(as_csv(rows), encoding="utf8", newline="")
        if len(tests) > 1:
            (results / "learning.svg").write_text(learning_chart(tests), encoding="utf8")
        if torture:
            write_json(results / "torture-test.json", torture)
        if picture:
            (folder / "picture.jpg").write_bytes(picture)

        needs = ["numpy", "mujoco"] + (["torch"] if about["instinct"] or about["sensors"] else [])
        versions = [f"{n}=={metadata.version(n).partition('+')[0]}" for n in needs]
        (folder / "requirements.txt").write_text("\n".join(versions) + "\n", encoding="utf8")
        if config and not needs_the_app(config):
            (folder / "requirements-training.txt").write_text(
                "-r requirements.txt\n--extra-index-url https://download.pytorch.org/whl/cu132\n"
                "torch==2.15.0+cu132\nmjlab==1.6.2\n",
                encoding="utf8",
            )
        (folder / ".gitignore").write_text("__pycache__/\nlogs/\n.venv/\n", encoding="utf8")
        (folder / "README.md").write_text(
            _readme(title, machine, about, config, tests, torture, checked, bool(picture), given),
            encoding="utf8",
        )
        for cache in folder.rglob("__pycache__"):
            shutil.rmtree(cache)
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for file in sorted(f for f in folder.rglob("*") if f.is_file()):
                z.write(file, f"{name}/{file.relative_to(folder).as_posix()}")
    return checked


def learning_chart(tests: list[dict[str, Any]]) -> str:
    """Walking speed after each stretch of practice, as a picture that GitHub shows.

    For a brain that goes to a flag it is the share of tries in which it got there.
    """
    flag = tests[-1].get("suite") == FLAG_SUITE
    if flag:
        tests = [t | {"speed": t["successes"] / t["trials"]} for t in tests]
    width, height, left, bottom, top, right = 720, 340, 56, 48, 56, 24
    most = max(t["steps"] for t in tests)
    ceiling = 1.0 if flag else max(0.8, *(t["speed"] for t in tests))

    def at(steps: float, speed: float) -> tuple[float, float]:
        x = left + (width - left - right) * steps / most
        return x, height - bottom - (height - bottom - top) * min(max(speed, 0), ceiling) / ceiling

    ink, soft, line, band = "#1c2b27", "#5b6b66", "#c98500", "#e7f1ec"
    low, high = at(0, 0.9 if flag else 0.35)[1], at(0, 1.0 if flag else 0.65)[1]
    title = "How often it reaches the flag" if flag else "Speed when asked for 0.5 m/s"
    about = "Tries that reached the flag" if flag else "Forward speed of the robot"
    good = "enough to pass" if flag else "right speed"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="Segoe UI, Arial, sans-serif" role="img">',
        f"<title>{about} after each stretch of practice</title>",
        f'<rect width="{width}" height="{height}" rx="8" fill="#ffffff"/>',
        f'<text x="{left}" y="28" font-size="17" font-weight="600" fill="{ink}">{title}</text>',
        f'<rect x="{left}" y="{high:.1f}" width="{width - left - right}" height="{low - high:.1f}" fill="{band}"/>',
        f'<text x="{width - right - 8}" y="{high + 16:.1f}" font-size="12" text-anchor="end" fill="{soft}">{good}</text>',
    ]
    for i in range(6 if flag else 5):
        value = 0.2 * i
        y = at(0, value)[1]
        parts.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#dde5e2"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="12" text-anchor="end" fill="{soft}">{f"{value:.0%}" if flag else f"{value:.1f}"}</text>'
        )
    for i in range(5):
        x = at(most * i / 4, 0)[0]
        parts.append(
            f'<text x="{x:.1f}" y="{height - bottom + 18}" font-size="12" text-anchor="middle" fill="{soft}">{most * i / 4e6:.0f}</text>'
        )
    parts.append(
        f'<text x="{(left + width - right) / 2}" y="{height - 8}" font-size="12" text-anchor="middle" fill="{soft}">million steps of practice</text>'
    )
    dots = [(*at(t["steps"], t["speed"]), t) for t in tests]
    parts.append(
        f'<polyline fill="none" stroke="{line}" stroke-width="2" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in dots)}"/>'
    )
    for x, y, t in dots:
        did = f"{t['successes']} of {t['trials']}" if flag else f"{t['speed']:.2f} m/s"
        words = f"{t['steps'] / 1e6:.1f} million steps: {did}, {'passed' if t['passed'] else 'not passed'}"
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{line if t["passed"] else "#ffffff"}" stroke="{line}" stroke-width="2"><title>{words}</title></circle>'
        )
    key = (
        "Filled dots passed the test: there in time, without falling, in 9 of 10 tries"
        if flag
        else "m/s. Filled dots passed the test: no falls, and the right speed in 9 of 10 tries"
    )
    parts.append(f'<text x="{left}" y="46" font-size="12" fill="{soft}">{key}</text>')
    return "\n".join([*parts, "</svg>\n"])


def _readme(title, machine, about, config, tests, torture, checked, picture, given) -> str:
    trained, flag = config is not None, about["flag"]
    verb = {"legs": "walk", "wheels": "drive", "rotors": "fly"}[machine.kind]
    if flag:
        verb += " to a flag"
    text = [f"# {escape(title)}", ""]
    if picture:
        text += [f"![The {machine.name} in the simulator](picture.jpg)", ""]
    if about["network"] and about["instinct"]:
        intro = f"A brain for a simulated {machine.name}: a neural network that learned to correct rules I wrote by hand."
    elif about["network"]:
        intro = f"A neural network that taught itself to {verb} by trial and error, in a simulated {machine.name}."
    else:
        intro = f"A hand-made controller for a simulated {machine.name}. Nothing here was learned by a network."
    if given:
        intro += f" This brain came with {MADE_WITH}, already trained. I didn't train it myself."
    text += [intro, "", "## Results", "", "| Test | Result |", "|---|---|"]
    if tests:
        t = tests[-1]
        passed = "passed" if t["passed"] else "**not passed**"
        there = f", in {t['seconds']:.1f} seconds on average" if t.get("seconds") else ""
        text.append(
            f"| Reach the flag on its course, {t['trials']} times | {passed}: {t['successes']} of {t['trials']}{there}, {t['falls']} falls |"
            if flag
            else f"| Go at 0.5 m/s for 10 seconds, {t['trials']} times | {passed}: {t['successes']} of {t['trials']}, average {t['speed']:.2f} m/s, {t['falls']} falls |"
        )
        first = next((x for x in tests if x["passed"]), None)
        if first:
            text.append(
                f"| First time it passed | after {first['steps'] / 1e6:.1f} million steps of practice |"
            )
    if torture:
        text.append(
            f"| Shoves, slippery floors, broken limbs and obstacles | {torture['score']} of 100 points |"
        )
    ending = "stayed up" if checked["stayed_up"] else "**fell**"
    went = f"{checked['speed']:.2f} m/s when asked for 0.50"
    if flag:
        got = checked["reached"]
        went = (
            f"reached a flag on an empty floor in {got:.1f} s"
            if got
            else "**didn't reach the flag**"
        )
    text.append(f"| `python watch.py --no-window` | {went}, {ending} |")
    text.append("")
    if len(tests) > 1:
        text += ["![Test results after each stretch of practice](results/learning.svg)", ""]
    text += [
        "All of this is simulation. Nothing was tried on a real robot.",
        "",
        "## Run it",
        "",
        "Needs Python 3.12.",
        "",
        "```",
        "pip install -r requirements.txt",
        "python watch.py",
        "```",
        "",
    ]
    if trained and not needs_the_app(config):
        text += [
            "To train it again you need an NVIDIA graphics card:",
            "",
            "```",
            "pip install -r requirements-training.txt",
            "python train.py",
            "```",
            "",
        ]
    elif trained:
        text += [
            f"`train.py` needs {MADE_WITH}'s engine, because {needs_the_app(config)}.",
            "",
        ]
    text += ["## How it works", ""]
    if about["network"]:
        text.append(
            f"50 times a second, `brain.py` turns {sum(about['senses'].values())} measurements into {len(about['motors'])} motor commands."
        )
    else:
        text.append(
            f"50 times a second, `instinct.py` turns measurements into {len(about['motors'])} motor commands."
        )
    if trained:
        changed = [
            f"{g.plain.lower()} {config.goals[g.name]:g}{g.unit}"
            for g in GOALS
            if g.only in ("", machine.kind) and config.goals[g.name] != g.default
        ]
        text.append(
            f"It learned with PPO, a reinforcement learning method, from {config.rounds * config.robots * STEPS_PER_ROUND / 1e6:.0f} million "
            f"steps by {config.robots:,} simulated copies at once, with seed {config.seed}. "
            + (
                f"I changed these goals: {', '.join(changed)}."
                if changed
                else "The goals were the standard ones."
            )
        )
    text += [
        "",
        "## What I learned",
        "",
        "_Write three or four sentences here: what you tried, what surprised you, and what you would try next. This is the part people read._",
        "",
        "## Credits",
        "",
        f"Made with {MADE_WITH}. Physics by [MuJoCo](https://mujoco.org)"
        + (
            ", training by [mjlab](https://github.com/mujocolab/mjlab) and [RSL-RL](https://github.com/leggedrobotics/rsl_rl)"
            if trained
            else ""
        )
        + f". Robot model: {machine.name}, {machine.licence}, see `robot/`.",
        "",
    ]
    return "\n".join(text)
