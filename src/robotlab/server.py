"""The local web server. It only calls the public engine; it has no physics of its own.

Being on 127.0.0.1 is not enough protection, because any website open in the same browser can try
to reach a local port. So every request must use our own host name, and the API and live stream
need a secret cookie that is only given to our own page.
"""

import asyncio
import dataclasses
import json
import re
import secrets
import threading
from contextlib import asynccontextmanager
from http.cookies import SimpleCookie
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import Headers

from .desk import TortureDesk
from .doctor import training_problems
from .jobs import TrainingJobs
from .library import rest_brain
from .play import REST, PlaySession, brain_choice
from .robots import MachineError, load_robot, robot_names
from .runs import GOALS, ConfigError, TrainConfig, write_json
from .simulation import Simulation
from .view import mesh_bytes, scene_description
from .worlds import KINDS, PRESETS, World, WorldError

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
    steps: int = Field(TrainConfig.steps, ge=1_000_000, le=200_000_000)
    seed: int = Field(0, ge=0, le=2**31 - 1)


class TortureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    brains: list[str] = Field(min_length=1, max_length=4)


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
    shapes = {"version": 0, "sim": None, "scene": None}  # the scene on show, never stepped
    shapes_lock = threading.Lock()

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
        run, _, steps = id.partition("/")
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
        return [*found, {"id": "stand", "label": REST["label"]}]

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
            "goals": [dataclasses.asdict(g) for g in GOALS],
            "steps": TrainConfig.steps,
            "pretrained": plugin.pretrained,
        }

    @app.get("/api/computer")
    def get_computer():
        return {"problems": training_problems()}

    @app.get("/api/runs")
    def get_runs():
        return jobs.list()

    @app.post("/api/runs", status_code=201)
    def start_run(new: NewRun):
        try:
            return {"id": jobs.start(TrainConfig(**new.model_dump()))}
        except ConfigError as e:
            raise HTTPException(422, str(e)) from None
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from None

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
