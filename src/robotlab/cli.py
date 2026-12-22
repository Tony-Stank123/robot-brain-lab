"""Command line: `robotlab serve` and `robotlab stand`."""

import argparse
import socket
import sys
import threading
import webbrowser


def _port_is_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def serve(port: int, open_browser: bool) -> int:
    if not _port_is_free(port):
        print(
            f"Port {port} is already in use. Is the app already open? Try: robotlab serve --port {port + 1}"
        )
        return 1
    import uvicorn

    from .server import create_app

    url = f"http://127.0.0.1:{port}"
    print(f"Robot Brain Lab is starting at {url}  (press Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(
        create_app(port),
        host="127.0.0.1",
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=2,
    )
    return 0


def stand(robot: str, seconds: float) -> int:
    """The same standing dog without a browser. Exit code 0 means it is still up."""
    from .brains import StandBrain
    from .physics import physics_hash
    from .robots import load_robot
    from .simulation import Simulation

    sim = Simulation(robot, StandBrain(len(load_robot(robot).motors)))
    for _ in range(round(seconds / sim.decision_seconds)):
        sim.step()
    s = sim.status()
    print(f"{sim.robot.name}, {s.time:.1f} s simulated, physics {physics_hash(sim.model)}")
    print(
        f"height {s.height * 100:.1f} cm, tilt {s.tilt_degrees:.1f} degrees, feet down {sum(s.feet_down)} of 4"
    )
    print("Fell over." if s.fallen else "Still standing.")
    return 1 if s.fallen else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="robotlab", description="Robot Brain Lab")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("serve", help="open the app in your browser")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-open", action="store_true", help="do not open a browser window")
    p = commands.add_parser("stand", help="simulate a standing robot without the browser")
    p.add_argument("--robot", default="unitree_go1")
    p.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args(argv)
    if args.command == "serve":
        return serve(args.port, not args.no_open)
    return stand(args.robot, args.seconds)


if __name__ == "__main__":
    sys.exit(main())
