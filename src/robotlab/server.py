"""The local web server. It only calls the public engine; it has no physics of its own.

Being on 127.0.0.1 is not enough protection, because any website open in the same browser can try
to reach a local port. So every request must use our own host name, and the API and live stream
need a secret cookie that is only given to our own page.
"""

import asyncio
import json
import secrets
from contextlib import asynccontextmanager
from http.cookies import SimpleCookie
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers

from .brains import StandBrain
from .play import PlaySession
from .robots import load_robot
from .simulation import Simulation
from .view import mesh_bytes, scene_description

WEB_DIR = Path(__file__).parent / "web_dist"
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


def create_app(port: int, robot: str = "unitree_go1", web_dir: Path = WEB_DIR) -> FastAPI:
    token, cookie = secrets.token_urlsafe(32), f"robotlab_{port}"
    session = PlaySession(robot)
    still = Simulation(
        robot, StandBrain(len(load_robot(robot).motors))
    )  # shapes only, never stepped
    scene = scene_description(still)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        session.start()
        yield
        session.stop()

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
        return scene

    @app.get("/api/mesh/{mesh}")
    def get_mesh(mesh: int):
        try:
            return Response(mesh_bytes(still.model, mesh), media_type="application/octet-stream")
        except IndexError:
            raise HTTPException(404, "No such shape") from None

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
                    session.command(json.loads(await ws.receive_text())["command"])
                except (ValueError, KeyError, TypeError):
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
