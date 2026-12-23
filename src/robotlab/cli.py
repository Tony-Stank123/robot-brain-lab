"""The `robotlab` command line."""

import argparse
import contextlib
import json
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path


def _port_is_free(port: int) -> bool:
    with socket.socket() as s:
        if sys.platform == "win32":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:  # a port that was in use a moment ago is free again
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


START_AGAIN = 3  # exit code that asks the Windows app to start the engine again


def serve(port: int, open_browser: bool, until_gone: str | None = None) -> int:
    if not _port_is_free(port):
        print(
            f"Port {port} is already in use. Is the app already open? Try: robotlab serve --port {port + 1}"
        )
        return 1
    url = f"http://127.0.0.1:{port}"
    print(f"Robot Brain Lab is starting at {url}  (press Ctrl+C to stop)", flush=True)

    from .play import PlaySession

    session = PlaySession("unitree_go1")
    session.start()  # its process loads for seconds, and so do the lines below. Together that takes half the time

    import uvicorn

    from .server import create_app

    if open_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    app, again = create_app(port, session=session), []
    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=2
    )
    server = uvicorn.Server(config)

    def stop() -> None:
        server.should_exit = True

    if until_gone:

        def restart() -> None:
            again.append(True)
            stop()

        def watch() -> None:
            while Path(until_gone).exists():
                time.sleep(0.2)
            stop()

        app.state.restart = restart
        threading.Thread(target=watch, daemon=True).start()
    with contextlib.suppress(KeyboardInterrupt):
        server.run()
    if not server.started:
        return 1
    return START_AGAIN if again else 0


def stand(robot: str, seconds: float) -> int:
    """A machine at rest, without a browser. Exit code 0 means it is still up."""
    from .library import rest_brain
    from .physics import physics_hash
    from .simulation import Simulation

    sim = Simulation(robot, rest_brain(robot))
    for _ in range(round(seconds / sim.decision_seconds)):
        sim.step()
    s = sim.status()
    print(f"{sim.robot.name}, {s.time:.1f} s simulated, physics {physics_hash(sim.model)}")
    print(
        f"height {s.height * 100:.1f} cm, tilt {s.tilt_degrees:.1f} degrees, touching the ground {sum(s.feet_down)} of {len(s.feet_down)}"
    )
    print("Fell over." if s.fallen else "Still standing.")
    return 1 if s.fallen else 0


def train(config: str, seed: int | None, steps: int | None, folder: str) -> int:
    """Train a brain. Every setting and result is saved in its own run folder."""
    import dataclasses

    from .runs import ConfigError, TrainConfig

    try:
        settings = TrainConfig.load(config)
        changes = {k: v for k, v in {"seed": seed, "steps": steps}.items() if v is not None}
        settings = dataclasses.replace(settings, **changes)
    except ConfigError as e:
        print(e)
        return 1
    from .train import train as run_training

    print(
        f"Training '{settings.name}': {settings.robots:,} copies of {settings.robot}, {settings.steps:,} steps."
    )
    print("Getting ready takes about a minute. Press Ctrl+C to stop early.", flush=True)
    try:
        run = run_training(settings, Path(folder))
    except KeyboardInterrupt:
        print("Stopped. The last saved brain, if any, is in the run folder.")
        return 1
    except RuntimeError as e:
        print(f"Training stopped: {e}")
        if "memory" in str(e).lower():
            print("Close games and other heavy programs, or use fewer robots, then try again.")
        return 1
    brain = run / "brain.pt"
    print(f"Done. Test it with: robotlab eval {brain}")
    return 0


def deploy(path: str, robot: str | None, out: str | None) -> int:
    """Pack a brain for a real robot, with its training data. Runs any code inside the brain."""
    from .deploy import deploy as pack
    from .designs import read_design
    from .learned import brain_about

    try:
        if robot is None:
            design = path.endswith(".json")
            robot = (read_design(Path(path)) if design else brain_about(Path(path)))["robot"]
        target = Path(out or f"{Path(path).stem}-for-{robot}.zip")
        about = pack(path, robot, target)
    except (OSError, ValueError) as e:
        print(e)
        return 1
    result = about["checked_in_simulation"]
    print(f"Saved {target}. Read the README.md inside it first.")
    print(
        "The exported controller drove the simulated machine well."
        if result["worked"]
        else f"Warning: the exported controller did not drive the simulated machine well: {result['ended']}, {result['speeds']} m/s."
    )
    return 0


def project(
    path: str,
    robot: str | None,
    out: str | None,
    title: str,
    picture: str | None,
    torture: str | None,
) -> int:
    """Pack a brain as a project of your own, with code and results. Runs any code inside the brain."""
    from .designs import read_design
    from .learned import brain_about
    from .project import make_project

    try:
        if robot is None:
            design = path.endswith(".json")
            robot = (read_design(Path(path)) if design else brain_about(Path(path)))["robot"]
        target = Path(out or f"{Path(path).stem}-project.zip")
        photo = Path(picture).read_bytes() if picture else b""
        result = json.loads(Path(torture).read_text("utf8")) if torture else None
        checked = make_project(path, robot, target, title, photo, result)
    except (OSError, ValueError, RuntimeError) as e:
        print(e)
        return 1
    print(f"Saved {target}. Unpack it and start with the README.md inside.")
    print(
        f"Tried its watch.py: asked for {checked['asked']} m/s, it moved at {checked['speed']} m/s."
    )
    return 0


def parameters(robot: str) -> int:
    """Print every number that [expert] in a settings file can change."""
    from .tasks import expert_settings

    for path, value in expert_settings(robot).items():
        print(f'"{path}" = {str(value).lower() if isinstance(value, bool) else value}')
    return 0


def study(config: str) -> int:
    """Compare several ways of making a brain. Stop it with Ctrl+C, and start it again to go on."""
    from .runs import ConfigError
    from .study import STUDIES, Study, run_study, table

    try:
        plan = Study.load(config)
        done = run_study(plan, say=lambda text: print(text, flush=True))
    except KeyboardInterrupt:
        print("Stopped. Run the same command to go on.")
        return 1
    except (ConfigError, RuntimeError) as e:
        print(e)
        return 1
    print(table(done))
    (STUDIES / plan.name / "summary.md").write_text(table(done) + "\n", encoding="utf8")
    return 0


def resume(run: str) -> int:
    from .train import run_training

    if not (Path(run) / "resume.pt").exists():
        print(f"There is nothing to continue in {run}.")
        return 1
    try:
        run_training(Path(run))
    except KeyboardInterrupt:
        return 1
    except RuntimeError as e:
        print(f"Training stopped: {e}")
        return 1
    print(f"Done. Test it with: robotlab eval {Path(run) / 'brain.pt'}")
    return 0


def rerun(run: str, folder: str) -> int:
    """Train again with exactly the settings of an earlier run."""
    from .physics import physics_hash
    from .robots import load_robot
    from .runs import load_config

    try:
        config = load_config(Path(run))
        manifest = json.loads((Path(run) / "manifest.json").read_text(encoding="utf8"))
    except (OSError, ValueError) as e:
        print(f"Can't read {run}: {e}")
        return 1
    if manifest.get("physics") != physics_hash(load_robot(config.robot).build_model()):
        print("Warning: the physics has changed since that run, so results will differ.")
    print(
        "Same settings and seed. Graphics cards don't repeat sums exactly, so expect similar, not equal."
    )
    from .train import train as run_training

    run_training(config, Path(folder))
    return 0


def plot(paths: list[str], out: str, metric: str) -> int:
    """Learning curves for papers and slides: a study with confidence bands, or single runs."""
    from .plot import plot as draw

    try:
        draw([Path(p) for p in paths], Path(out), metric)
    except (OSError, ValueError, KeyError) as e:
        print(f"Can't plot this: {e}")
        return 1
    print(f"Saved {out}")
    return 0


def doctor() -> int:
    """Say whether this computer is ready to train."""
    from .doctor import training_problems

    problems = training_problems()
    print("\n".join(problems) or "Ready to train.")
    return 1 if problems else 0


def torture(path: str) -> int:
    """Shoves, slippery floors, broken parts and obstacles, the same for every brain."""
    from .learned import LearnedBrain
    from .library import open_brain
    from .runs import write_json
    from .torture import torture as run_torture

    try:
        robot = LearnedBrain.load(Path(path)).info["robot"]
        result = run_torture(open_brain(path, robot), robot)
    except (OSError, ValueError) as e:
        print(e)
        return 1
    print(f"{result['suite']}: {result['score']} out of 100")
    for group in result["groups"]:
        print(f"\n{group['name']}: {group['score']}")
        for r in group["results"]:
            print(f"  {r['label']:24s} kept going {r['kept_going']} of {r['trials']}")
    write_json(Path(path).with_name(f"{Path(path).stem}.{result['suite']}.json"), result)
    return 0


def _evaluate_flag(brain, robot: str, path: Path) -> int:
    import dataclasses

    from .evaluate import evaluate_flag
    from .runs import write_json
    from .worlds import World

    report = evaluate_flag(brain, robot, World.from_dict(brain.info["world"]))
    print(f"{report.suite}: reach the flag on its own course within {report.allowed:.0f} s\n")
    print("trial  result   seconds")
    for t in report.trials:
        result = "reached" if t.reached else "fell" if t.fell else "late"
        print(f"{t.trial + 1:5d}  {result:7s}  {t.seconds:7.2f}")
    print(f"\nReached it in {report.successes} of {len(report.trials)} trials (9 needed).")
    print("PASSED" if report.passed else "NOT PASSED")
    extra = {"successes": report.successes, "passed": report.passed, "brain": brain.info}
    write_json(
        path.with_name(f"{path.stem}.{report.suite}.json"), dataclasses.asdict(report) | extra
    )
    return 0 if report.passed else 1


def evaluate(path: str, suite_name: str | None, video: str | None) -> int:
    """Judge a trained brain. Exit code 0 means it passed."""
    import dataclasses

    from .evaluate import SUITES, suite_for
    from .evaluate import evaluate as run_suite
    from .learned import LearnedBrain
    from .physics import physics_hash
    from .robots import load_robot
    from .runs import write_json

    try:
        brain = LearnedBrain.load(Path(path))
    except FileNotFoundError:
        print(f"There is no brain file at {path}.")
        return 1
    except ValueError as e:
        print(e)
        return 1
    robot = brain.info["robot"]
    if brain.seeks_flag and not suite_name:
        if video:
            print("A video of the flag test can't be made here. Record one in the app instead.\n")
        return _evaluate_flag(brain, robot, Path(path))
    suite = SUITES[suite_name] if suite_name else suite_for(robot)
    physics = physics_hash(load_robot(robot).build_model())
    if brain.info.get("physics") not in (None, physics):
        print("Warning: this brain was trained with different physics settings.")
    report = run_suite(brain, robot, suite)

    print(f"{suite.name}: walk forward at {suite.command[0]} m/s for {suite.seconds:.0f} s\n")
    print("trial  result  speed  walked  steps/s per foot")
    for t in report.trials:
        result = "fell" if t.fell else "ok" if suite.passes(t) else "missed"
        lifts = " ".join(f"{n:.1f}" for n in t.lifts_per_second)
        print(f"{t.trial + 1:5d}  {result:6s}  {t.speed:5.2f}  {t.distance:4.1f} m  {lifts}")
    print(
        f"\nFollowed the command in {report.successes} of {suite.trials} trials ({suite.needed} needed)."
    )
    for problem in report.problems:
        print(f"Problem: {problem}")
    print("PASSED" if report.passed else "NOT PASSED")

    result = dataclasses.asdict(report) | {
        "successes": report.successes,
        "problems": report.problems,
        "passed": report.passed,
        "physics": physics,
        "brain": brain.info,
    }
    # JSON has no infinity: work per metre is infinite when the robot doesn't move
    result = json.loads(json.dumps(result), parse_constant=lambda _: None)
    write_json(Path(path).with_name(f"{Path(path).stem}.{suite.name}.json"), result)
    if video:
        from .video import record

        record(brain, robot, suite, 0, Path(video))
        print(f"Saved a video of trial 1: {video}")
    return 0 if report.passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="robotlab", description="Robot Brain Lab")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("serve", help="open the app in your browser")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-open", action="store_true", help="do not open a browser window")
    p.add_argument("--until-gone", metavar="FILE", help="stop when this file is deleted")
    p = commands.add_parser("stand", help="simulate a standing robot without the browser")
    p.add_argument("--robot", default="unitree_go1")
    p.add_argument("--seconds", type=float, default=10)
    p = commands.add_parser("train", help="train a walking brain on the graphics card")
    p.add_argument("config", help="settings file, such as configs/walk.toml")
    p.add_argument("--seed", type=int, help="replace the seed in the settings file")
    p.add_argument("--steps", type=int, help="replace the number of steps in the settings file")
    p.add_argument("--runs", default="runs", help="folder for run records")
    p = commands.add_parser("resume", help="continue a paused or interrupted training run")
    p.add_argument("run", help="run folder, such as runs/2026-12-23_002301_walk_s0")
    p = commands.add_parser("parameters", help="list every number an expert can change")
    p.add_argument("--robot", default="unitree_go1")
    p = commands.add_parser("study", help="compare several methods over several seeds")
    p.add_argument("config", help="study file, such as configs/instinct-study.toml")
    p = commands.add_parser("deploy", help="pack a brain and its training data for a real robot")
    p.add_argument("brain", help="brain file, such as runs/.../brain.pt or brains/name.json")
    p.add_argument("--robot", help="default: the machine it was made for")
    p.add_argument("--out", help="zip file to write")
    p = commands.add_parser(
        "project", help="pack a brain as a project folder with code and results"
    )
    p.add_argument("brain", help="brain file, such as runs/.../brain.pt or brains/name.json")
    p.add_argument("--robot", help="default: the machine it was made for")
    p.add_argument("--out", help="zip file to write")
    p.add_argument("--title", default="My robot brain")
    p.add_argument("--picture", help="a JPEG for the README")
    p.add_argument("--torture", help="a JSON file with one torture test result")
    p = commands.add_parser("rerun", help="train again with the settings of an earlier run")
    p.add_argument("run", help="run folder")
    p.add_argument("--runs", default="runs", help="folder for run records")
    p = commands.add_parser("plot", help="save learning curves as SVG, PDF or PNG")
    p.add_argument("paths", nargs="+", help="one study folder, or one or more run folders")
    p.add_argument("--out", default="curves.svg")
    p.add_argument(
        "--metric", default="", help="any column of training.csv. Default: speed in the test"
    )
    commands.add_parser("doctor", help="check that this computer is ready to train")
    p = commands.add_parser("eval", help="test a trained brain")
    p.add_argument("brain", help="brain file, such as runs/.../brain.pt")
    p.add_argument(
        "--suite", choices=["walk-flat@1", "move@1"], help="default: the one for its machine"
    )
    p.add_argument("--video", help="also save a video of trial 1, such as walk.mp4")
    p = commands.add_parser("torture", help="shoves, ice, broken parts and obstacles")
    p.add_argument("brain", help="brain file, such as runs/.../brain.pt")
    args = parser.parse_args(argv)
    if args.command == "torture":
        return torture(args.brain)
    if args.command == "train":
        return train(args.config, args.seed, args.steps, args.runs)
    if args.command == "deploy":
        return deploy(args.brain, args.robot, args.out)
    if args.command == "project":
        return project(args.brain, args.robot, args.out, args.title, args.picture, args.torture)
    if args.command == "parameters":
        return parameters(args.robot)
    if args.command == "rerun":
        return rerun(args.run, args.runs)
    if args.command == "plot":
        return plot(args.paths, args.out, args.metric)
    if args.command == "study":
        return study(args.config)
    if args.command == "resume":
        return resume(args.run)
    if args.command == "doctor":
        return doctor()
    if args.command == "eval":
        return evaluate(args.brain, args.suite, args.video)
    if args.command == "serve":
        return serve(args.port, not args.no_open, args.until_gone)
    return stand(args.robot, args.seconds)


if __name__ == "__main__":
    sys.exit(main())
