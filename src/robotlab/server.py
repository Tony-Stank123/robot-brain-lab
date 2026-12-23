"""The local web server. It only calls the public engine; it has no physics of its own.

Being on 127.0.0.1 is not enough protection, because any website open in the same browser can try
to reach a local port. So every request must use our own host name, and the API and live stream
need a secret cookie that is only given to our own page.
"""

import asyncio
import contextlib
import dataclasses
import json
import re
import secrets
import subprocess
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from http.cookies import SimpleCookie
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import Headers

from . import designs
from .blocks import BLOCKS, motor_choices, plain_name, sense_choices, starter
from .designs import design_code, read_design, save_design
from .desk import TortureDesk
from .doctor import training_problems
from .jobs import TrainingJobs
from .learned import brain_about
from .library import rest_brain
from .pack import MISSING, PackError, TrainingPack, can_train
from .play import REST, PlaySession, brain_choice
from .programs import ProgramError
from .robots import MachineError, load_robot, robot_names
from .runs import GOALS, ConfigError, TrainConfig, filled_in, write_json
from .simulation import Simulation
from .study import all_studies
from .view import mesh_bytes, scene_description
from .workbench import try_out
from .worlds import KINDS, PRESETS, World, WorldError

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
WEB_DIR = Path(__file__).parent / "web_dist"
WORLDS = Path("worlds")
SAFE_NAME = re.compile(r"[\w][\w \-]{0,39}")
_NO_BUILD = "<p>The web page has not been built yet. In the <b>web</b> folder, run <code>npm run build</code>.</p>"


class LocalOnly:
    """Refuse requests from other host names, other websites, or without our cookie."""

    def __init__(self, app, port: int, cookie: str, token: str):
        self.app, self.cookie, self.token = app, cookie, token
        self.hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _allowed(self, scope) -> bool:
        headers = Headers(scope=scope)
        if headers.get("host") not in self.hosts:
            return False
        origin = headers.get("origin")
        if origin is not None and origin not in {f"http://{h}" for h in self.hosts}:
            return False
        if scope["path"].startswith(("/api", "/ws")):
            sent = SimpleCookie(headers.get("cookie", "")).get(self.cookie)
            return sent is not None and secrets.compare_digest(sent.value, self.token)
        return True

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan" or self._allowed(scope):
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await receive()
            await send({"type": "websocket.close", "code": 1008})
        else:
            await Response("This address only works from the Robot Brain Lab page.", 403)(
                scope, receive, send
            )


class NewRun(BaseModel):
    """What the Train screen sends. Anything unknown is refused."""

    model_config = ConfigDict(extra="forbid")
    goals: dict[str, float] = {}
    robot: str = "unitree_go1"
    name: str = "walk"
    instinct: str = ""  # one of your designs, to train a hybrid
    correction: float = 0.5
    sensors: list[str] = []
    rhythm: float = 0.0
    memory: int = 0
    real_senses: bool = False
    world: dict = {}
    injury: str = ""
    start_from: str = ""
    steps: int = Field(TrainConfig.steps, ge=1_000_000, le=200_000_000)
    seed: int = Field(0, ge=0, le=2**31 - 1)


class TortureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    brains: list[str] = Field(min_length=1, max_length=4)


def _design_file(name: str) -> Path:
    file = designs.BRAINS / f"{designs.checked_name(name)}.json"
    if not file.exists():
        raise KeyError(name)
    return file


def _design_or_none(file: Path) -> dict | None:
    try:
        return read_design(file)
    except (OSError, ValueError):
        return None


def _with_sensors(design: dict) -> dict:
    """Give a design its own copy of every sensor it uses, so that it keeps working when shared."""
    if design.get("kind") == "blocks":
        nodes = design.get("blocks", {}).get("nodes", [])
        used = {str(n.get("settings", {}).get("sense", "")).rpartition(".")[0] for n in nodes}
    else:
        used = set(design.get("sensors") or ())
    yours = used & set(designs.sensor_names())
    kept = design.get("sensors") if isinstance(design.get("sensors"), dict) else {}
    texts = {n: t for n, t in kept.items() if n in used} | {
        n: designs.sensor_text(n) for n in yours
    }
    return designs.checked_design(design | {"sensors": texts})


def _only_ours(design: dict) -> bool:
    return design["kind"] == "blocks" and not design["sensors"]


def _world_or_none(file: Path) -> dict | None:
    try:
        return World.load(file).to_dict()
    except (OSError, WorldError):
        return None


def create_app(
    port: int, robot: str = "unitree_go1", web_dir: Path = WEB_DIR, runs_dir: Path = Path("runs")
) -> FastAPI:
    token, cookie = secrets.token_urlsafe(32), f"robotlab_{port}"
    session, jobs, desk = PlaySession(robot), TrainingJobs(runs_dir), TortureDesk(runs_dir)
    pack = TrainingPack.of_this_app()
    shapes = {"version": 0, "sim": None, "scene": None}  # the scene on show, never stepped
    shapes_lock = threading.Lock()
    parameters: dict[str, dict] = {}  # by machine. Slow to work out, and always the same

    def scene_now() -> dict:
        """Describe what is on show. Rebuilt only when the machine, world or number of rivals changes."""
        with shapes_lock:
            stage = dict(session.stage)
            if shapes["version"] != stage["version"]:
                sim = Simulation(
                    stage["robot"], rest_brain(stage["robot"]), World.from_dict(stage["world"])
                )
                lanes = 2 if stage["rival"] else 1
                shapes.update(
                    version=stage["version"],
                    sim=sim,
                    scene=scene_description(sim, stage["version"], lanes),
                )
            return shapes["scene"]

    def find_brain(id: str, robot: str) -> tuple[dict, str]:
        """Ids are 'walker', 'stand', or '<run>/<steps>' for a brain you trained.

        Returns the brain, and the machine it was made for.
        """
        if id == "stand":
            return dict(REST), robot
        if id == "walker":
            path = load_robot(robot).pretrained_path
            if not path.exists():
                raise KeyError(id)
            return brain_choice(id, "Pre-trained", str(path)), robot
        if id.startswith("design:"):
            design = read_design(_design_file(id.removeprefix("design:")))
            path = _design_file(design["name"])
            return brain_choice(id, design["name"], str(path)), design["robot"]
        if id.startswith("file:"):
            path = designs.BRAINS / f"{designs.checked_name(id.removeprefix('file:'))}.pt"
            if not path.exists():
                raise KeyError(id)
            return brain_choice(id, path.stem, str(path)), brain_about(path)["robot"]
        run, _, steps = id.partition("/")
        if not steps.isdecimal():
            raise KeyError(id)
        path = jobs.brain_file(run, int(steps))
        label = f"Trained here, {int(steps) / 1e6:.1f} million steps"
        return brain_choice(id, label, str(path)), jobs.robot_of(run)

    def choose_brain(id: str) -> None:
        brain, made_for = find_brain(id, session.stage["robot"])
        changes = {"brain": brain}
        if made_for != session.stage["robot"]:
            changes |= {"robot": made_for, "rival": None}
        session.set_stage(**changes)

    def choose_rival(id: str | None) -> None:
        if id is None:
            session.set_stage(rival=None)
            return
        brain, made_for = find_brain(id, session.stage["robot"])
        if made_for != session.stage["robot"]:
            raise ValueError("Two different machines can't share the Arena.")
        session.set_stage(rival=brain)

    def choose_machine(name: str) -> None:
        machine = load_robot(name)
        first = "walker" if machine.pretrained_path.exists() else "stand"
        session.set_stage(robot=name, brain=find_brain(first, name)[0], rival=None)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        session.start()
        choose_machine(robot)
        session.steer(0.5, 0, 0)
        yield
        session.stop()
        jobs.close()
        desk.close()

    app = FastAPI(
        title="Robot Brain Lab", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
    )
    app.state.restart = None  # set by whatever started the server, if it can start it again
    app.add_middleware(LocalOnly, port=port, cookie=cookie, token=token)

    @app.get("/")
    def page():
        index = web_dir / "index.html"
        if not index.exists():
            return HTMLResponse(_NO_BUILD, 503)
        response = HTMLResponse(
            index.read_text(encoding="utf8"), headers={"Cache-Control": "no-store"}
        )
        response.set_cookie(cookie, token, httponly=True, samesite="strict")
        return response

    @app.get("/api/scene")
    def get_scene():
        return scene_now()

    @app.get("/api/mesh/{mesh}")
    def get_mesh(mesh: int):
        try:
            scene_now()
            return Response(
                mesh_bytes(shapes["sim"].model, mesh), media_type="application/octet-stream"
            )
        except IndexError:
            raise HTTPException(404, "No such shape") from None

    @app.get("/api/machines")
    def get_machines():
        found = []
        for name in robot_names():
            try:
                m = load_robot(name)
                found.append(
                    {
                        "id": name,
                        "name": m.name,
                        "kind": m.kind,
                        "motors": len(m.motors),
                        "limbs": list(m.limbs),
                        "feet": list(m.foot_names),
                        "steer_limits": m.steer_limits,
                        "pretrained": m.pretrained if m.pretrained_path.exists() else None,
                    }
                )
            except MachineError as e:
                found.append({"id": name, "name": name, "problem": str(e)})
        return found

    @app.post("/api/machine/{name}", status_code=202)
    def set_machine(name: str):
        try:
            choose_machine(name)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @app.get("/api/worlds")
    def get_worlds():
        saved = {f.stem: _world_or_none(f) for f in sorted(WORLDS.glob("*.json"))}
        return {
            "kinds": {k: dataclasses.asdict(v) for k, v in KINDS.items()},
            "presets": {k: v.to_dict() for k, v in PRESETS.items()},
            "saved": {k: v for k, v in saved.items() if v},
            "now": World.from_dict(session.stage["world"]).to_dict(),
        }

    @app.post("/api/world", status_code=202)
    def set_world(world: dict):
        try:
            session.set_stage(world=World.from_dict(world).to_dict())
        except WorldError as e:
            raise HTTPException(422, str(e)) from None

    @app.post("/api/worlds/{name}", status_code=201)
    def save_world(name: str, world: dict):
        if not SAFE_NAME.fullmatch(name):
            raise HTTPException(422, "Use letters, numbers, spaces, - and _ in the name.")
        try:
            checked = World.from_dict(world | {"name": name})
        except WorldError as e:
            raise HTTPException(422, str(e)) from None
        WORLDS.mkdir(exist_ok=True)
        write_json(WORLDS / f"{name}.json", checked.to_dict())

    @app.get("/api/brains")
    def get_brains():
        """Every brain that fits the machine on show, best known first."""
        robot = session.stage["robot"]
        found = []
        if load_robot(robot).pretrained_path.exists():
            found.append({"id": "walker", "label": "Pre-trained"})
        for run in jobs.list():
            if run["robot"] == robot and run["newest"]:
                found.append(
                    {"id": f"{run['id']}/{run['newest']}", "run": run["id"], "steps": run["newest"]}
                )
        for file in sorted(designs.BRAINS.glob("*.json")):
            design = _design_or_none(file)
            if design and design["robot"] == robot:
                found.append(
                    {
                        "id": f"design:{design['name']}",
                        "label": design["name"],
                        "made": design["kind"],
                    }
                )
        for file in sorted(designs.BRAINS.glob("*.pt")):
            with contextlib.suppress(OSError, ValueError):
                if brain_about(file)["robot"] == robot:
                    found.append({"id": f"file:{file.stem}", "label": file.stem, "made": "file"})
        return [*found, {"id": "stand", "label": REST["label"]}]

    # Designing brains. Nothing here runs your code: `try_out` starts another program for that.

    @app.get("/api/editor")
    def get_editor():
        robot = session.stage["robot"]
        machine = load_robot(robot)
        sensors, problems = {}, {}
        for name in designs.sensor_names():
            try:
                sensors[name] = designs.labels(designs.sensor_text(name))
            except ProgramError as e:
                problems[name] = str(e)
        return {
            "robot": robot,
            "blocks": {
                k: dataclasses.asdict(b) for k, b in BLOCKS.items() if b.only in ("", machine.kind)
            },
            "senses": {
                id: {"label": label, "sense": sense}
                for id, (sense, _, label) in sense_choices(machine, sensors).items()
            },
            "motors": list(motor_choices(machine)),
            "motor_names": [plain_name(machine, m) for m in machine.motors],
            "sizes": machine.senses,
            "sensors": sensors,
            "broken_sensors": problems,
            "starter": starter(robot),
        }

    @app.get("/api/designs/{name}")
    def get_design(name: str):
        return read_design(_design_file(name))

    @app.post("/api/code")
    def show_code(design: dict):
        """The Python made from a drawing."""
        return {"code": design_code(_with_sensors(design))}

    @app.put("/api/designs/{name}")
    def put_design(name: str, design: dict):
        """Check a design, save it, and say what is wrong with it, if anything."""
        clean = _with_sensors(design | {"name": name})
        if clean["kind"] == "blocks":  # made only of our own code, so there is nothing to try out
            design_code(clean)
        _, problem = (None, None) if _only_ours(clean) else try_out("brain", clean)
        save_design(clean, designs.BRAINS)
        return {"problem": problem}

    @app.delete("/api/designs/{name}", status_code=204)
    def delete_design(name: str):
        _design_file(name).unlink()

    @app.get("/api/sensors/{name}")
    def get_sensor(name: str):
        return {"name": name, "text": designs.sensor_text(name)}

    @app.put("/api/sensors/{name}")
    def put_sensor(name: str, sensor: dict):
        value = {"name": designs.checked_name(name), "text": str(sensor.get("text", ""))}
        _, problem = try_out("sensor", value | {"robot": session.stage["robot"]})
        designs.SENSORS.mkdir(exist_ok=True)
        (designs.SENSORS / f"{name}.py").write_text(value["text"], encoding="utf8")
        return {"problem": problem}

    @app.get("/api/export/{id:path}")
    def export_brain(id: str):
        """One file with everything the brain needs."""
        brain, _ = find_brain(id, session.stage["robot"])
        if brain["path"] is None:
            raise HTTPException(404, "The resting rule is built in, so there is nothing to export.")
        name = re.sub(r"[^\w\- ]+", "_", id.removeprefix("design:"))
        return FileResponse(brain["path"], filename=name + Path(brain["path"]).suffix)

    @app.get("/api/deploy/{id:path}")
    def deploy_brain(id: str):
        """A pack for a real robot. Made by another program, because it runs the brain's own code."""
        brain, robot = find_brain(id, session.stage["robot"])
        if brain["path"] is None:
            raise HTTPException(404, "The resting rule is built in, so there is nothing to export.")
        name = re.sub(r"[^\w\-]+", "_", id.removeprefix("design:")) + "-for-a-real-robot.zip"
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "pack.zip"
            command = [sys.executable, "-m", "robotlab.cli", "deploy", brain["path"]]
            try:
                done = subprocess.run(
                    [*command, "--robot", robot, "--out", str(out)],
                    check=False, capture_output=True, text=True, timeout=180, creationflags=NO_WINDOW,
                )  # fmt: skip
            except subprocess.TimeoutExpired:
                raise HTTPException(422, "It took too long to try this brain out.") from None
            if done.returncode:
                raise HTTPException(
                    422, done.stdout.strip()[-500:] or "This brain can't be exported."
                )
            data = out.read_bytes()
        headers = {"Content-Disposition": f'attachment; filename="{name}"'}
        return Response(data, media_type="application/zip", headers=headers)

    @app.post("/api/import", status_code=201)
    async def import_brain(request: Request, name: str):
        """Keep a brain from someone else. It isn't run until it is chosen."""
        data = await request.body()
        if len(data) > 50_000_000:
            raise HTTPException(413, "This file is too big to be a brain.")
        name = designs.checked_name(name)
        designs.BRAINS.mkdir(exist_ok=True)
        if any((designs.BRAINS / f"{name}{end}").exists() for end in (".json", ".pt")):
            raise HTTPException(409, f"You already have a brain called '{name}'.")
        if data[:1] == b"{":
            try:
                design = designs.checked_design(json.loads(data) | {"name": name})
            except ValueError as e:
                raise HTTPException(422, str(e)) from None
            save_design(design, designs.BRAINS)
            return {
                "id": f"design:{name}",
                "robot": design["robot"],
                "code": not _only_ours(design),
            }
        new = designs.BRAINS / f"{name}.new"
        new.write_bytes(data)
        try:
            about = brain_about(new)
        except ValueError:
            new.unlink()
            raise HTTPException(422, "This isn't a Robot Brain Lab brain.") from None
        new.replace(designs.BRAINS / f"{name}.pt")
        return {"id": f"file:{name}", "robot": about["robot"], "code": about["code"]}

    @app.exception_handler(KeyError)
    async def not_found(_, error: KeyError):
        return JSONResponse({"detail": "There is nothing with that name."}, status_code=404)

    @app.exception_handler(ProgramError)
    async def program_error(_, error: ProgramError):
        detail = {"detail": str(error), "node": getattr(error, "node", None)}
        return JSONResponse(detail, status_code=422)

    @app.get("/api/torture")
    def get_torture():
        return desk.state()

    @app.post("/api/torture", status_code=202)
    def start_torture(ask: TortureRequest):
        try:
            for id in ask.brains:
                brain, made_for = find_brain(id, session.stage["robot"])
                desk.add(id, brain, made_for)
        except (KeyError, ValueError):
            raise HTTPException(404, "No such brain") from None

    @app.get("/api/goals")
    def get_goals():
        plugin = load_robot(session.stage["robot"])
        return {
            "goals": [dataclasses.asdict(g) for g in GOALS if g.only in ("", plugin.kind)],
            "steps": TrainConfig.steps,
            "pretrained": plugin.pretrained,
        }

    @app.get("/api/computer")
    def get_computer():
        return {"problems": training_problems()}

    @app.get("/api/training-parts")
    def get_training_parts():
        return pack.state()

    @app.post("/api/training-parts", status_code=202)
    def get_the_training_parts():
        try:
            pack.start()
        except PackError as e:
            raise HTTPException(409, str(e)) from None

    @app.post("/api/restart", status_code=202)
    def restart():
        """Start the engine again, so that it finds the new parts. Only the Windows app can."""
        if pack.state()["state"] != "ready" or app.state.restart is None:
            raise HTTPException(409, "There is nothing new to start.")
        app.state.restart()

    @app.get("/api/runs")
    def get_runs():
        return jobs.list()

    @app.post("/api/runs", status_code=201)
    def start_run(new: NewRun):
        values = new.model_dump()
        values["sensors"] = {n: designs.sensor_text(n) for n in new.sensors}
        values["instinct"] = {}
        if new.instinct:
            design = read_design(_design_file(new.instinct))
            if design["robot"] != new.robot:
                raise HTTPException(422, f"'{new.instinct}' was made for another machine.")
            values["instinct"], problem = try_out("instinct", design)
            if problem:
                raise HTTPException(422, problem["message"])
        if new.start_from:  # the network can only go on with the same senses it already has
            earlier = run_action(jobs.config, new.start_from)
            for name in (
                "robot",
                "rhythm",
                "memory",
                "sensors",
                "instinct",
                "correction",
                "real_senses",
            ):
                values[name] = getattr(earlier, name)
        try:
            return {"id": jobs.start(TrainConfig(**values))}
        except (ConfigError, WorldError) as e:
            raise HTTPException(422, str(e)) from None
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from None

    # Lab Mode

    @app.get("/api/lab/parameters")
    def get_parameters():
        """Every number that can be changed for this machine, and what the settings mean."""
        robot = session.stage["robot"]
        if not can_train():
            raise HTTPException(409, MISSING)
        if robot not in parameters:
            found, problem = try_out("parameters", {"robot": robot}, seconds=90)
            if problem:
                raise HTTPException(422, problem["message"])
            parameters[robot] = found
        return {
            "defaults": dataclasses.asdict(TrainConfig(robot=robot)),
            "expert": parameters[robot],
        }

    @app.post("/api/lab/runs", status_code=201)
    def start_lab_run(values: dict):
        """Start a run with every setting open. Sensors, rewards, worlds and instincts may be given by name."""
        try:
            if unknown := values.keys() - {f.name for f in dataclasses.fields(TrainConfig)}:
                raise ConfigError(f"Unknown setting: {', '.join(sorted(unknown))}.")
            values = dict(values)
            if isinstance(name := values.get("instinct"), str):
                design = read_design(_design_file(name)) if name else {}
                values["instinct"], problem = try_out("instinct", design) if name else ({}, None)
                if problem:
                    raise ConfigError(problem["message"])
            return {"id": jobs.start(TrainConfig(**filled_in(values, designs.BRAINS)))}
        except (ConfigError, WorldError) as e:
            raise HTTPException(422, str(e)) from None
        except TypeError as e:
            raise HTTPException(422, f"These settings can't be used: {e}") from None
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from None

    @app.get("/api/lab/runs/{run}")
    def get_lab_run(run: str):
        return run_action(jobs.everything, run)

    @app.get("/api/lab/runs/{run}/training.csv")
    def get_csv(run: str):
        text = run_action(jobs.table, run)
        headers = {"Content-Disposition": f'attachment; filename="{run}.csv"'}
        return Response(text, media_type="text/csv", headers=headers)

    @app.get("/api/lab/studies")
    def get_studies():
        return all_studies(jobs.folder / "studies")

    @app.get("/api/lab/rewards")
    def get_rewards():
        return designs.reward_names()

    @app.get("/api/lab/rewards/{name}")
    def get_reward(name: str):
        return {"name": name, "text": designs.reward_text(name)}

    @app.put("/api/lab/rewards/{name}")
    def put_reward(name: str, reward: dict):
        value = {"name": designs.checked_name(name), "text": str(reward.get("text", ""))}
        _, problem = try_out("reward", value | {"robot": session.stage["robot"]})
        designs.REWARDS.mkdir(exist_ok=True)
        (designs.REWARDS / f"{name}.py").write_text(value["text"], encoding="utf8")
        return {"problem": problem}

    def run_action(action, run: str):
        try:
            return action(run)
        except KeyError:
            raise HTTPException(404, "No such training run") from None
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from None

    @app.get("/api/runs/{run}")
    def get_run(run: str):
        return run_action(jobs.detail, run)

    @app.post("/api/runs/{run}/pause", status_code=202)
    def pause_run(run: str):
        run_action(jobs.pause, run)

    @app.post("/api/runs/{run}/continue", status_code=202)
    def continue_run(run: str):
        run_action(jobs.resume, run)

    def handle(message: dict) -> None:
        if "steer" in message:
            session.steer(*message["steer"])
        elif "brain" in message:
            choose_brain(message["brain"])
        elif "rival" in message:
            choose_rival(message["rival"])
        elif "shove" in message:
            session.shove(*message["shove"])
        elif "grip" in message:
            session.grip(message["grip"])
        elif "load" in message:
            session.load(message["load"])
        elif "slope" in message:
            session.slope(message["slope"])
        elif "limb" in message:
            session.limb(*message["limb"])
        elif "height" in message:
            session.height(message["height"])
        else:
            session.command(message["command"])

    @app.websocket("/ws/view")
    async def view(ws: WebSocket):
        await ws.accept()

        loop, news = asyncio.get_running_loop(), asyncio.Event()
        unsubscribe = session.subscribe(lambda: loop.call_soon_threadsafe(news.set))
        news.set()  # send whatever is already known straight away

        async def send_live():
            """Send the newest frame as it arrives. A slow browser skips frames instead of lagging behind."""
            frame = status = None
            while True:
                await news.wait()
                news.clear()
                if session.frame is not None and session.frame is not frame:
                    frame = session.frame
                    await ws.send_bytes(frame)
                if session.status is not status:
                    status = session.status
                    await ws.send_text(json.dumps(status))

        sender = asyncio.create_task(send_live())
        try:
            while True:
                try:
                    handle(json.loads(await ws.receive_text()))
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue  # ignore messages we do not understand
        except WebSocketDisconnect:
            pass
        finally:
            unsubscribe()
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    if (web_dir / "assets").exists():
        app.mount("/assets", StaticFiles(directory=web_dir / "assets"))
    return app
