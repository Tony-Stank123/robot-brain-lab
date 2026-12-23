"""Try out your code in a program of its own, so a mistake or an endless loop can't hang the app."""

import multiprocessing as mp
from typing import Any

SECONDS = 25.0


def _work(what: str, value: dict[str, Any], pipe) -> None:
    import torch

    from .blocks import BlockError
    from .designs import as_instinct, design_brain
    from .programs import Reward, Sensor, check_brain, check_reward, check_sensor
    from .robots import load_robot

    torch.set_num_threads(1)
    try:
        if what == "sensor":
            machine = load_robot(value["robot"])
            check_sensor(
                Sensor(value["name"], value["text"]), len(machine.joints), len(machine.foot_geoms)
            )
            pipe.send(("ok", None))
        elif what == "reward":
            machine = load_robot(value["robot"])
            sizes = len(machine.joints), len(machine.foot_geoms), len(machine.motors)
            check_reward(Reward(value["name"], value["text"]), *sizes)
            pipe.send(("ok", None))
        elif what == "judge":
            from .judge import judge

            pipe.send(("ok", judge(value["name"], value["text"], value["robot"])))
        elif what == "parameters":
            from .tasks import expert_settings

            pipe.send(("ok", expert_settings(value["robot"])))
        elif what == "instinct":
            pipe.send(("ok", as_instinct(value)))
        else:
            check_brain(design_brain(value), load_robot(value["robot"]).senses)
            pipe.send(("ok", None))
    except BlockError as e:
        pipe.send(("problem", {"message": str(e), "node": e.node}))
    except Exception as e:  # noqa: BLE001 - your code can fail in any way
        pipe.send(("problem", {"message": str(e) or type(e).__name__, "node": None}))


def try_out(what: str, value: dict[str, Any], seconds: float = SECONDS) -> tuple[Any, dict | None]:
    """Returns (result, None) or (None, {"message", "node"})."""
    context = mp.get_context("spawn")
    pipe, child = context.Pipe(duplex=False)
    process = context.Process(target=_work, args=(what, value, child), daemon=True)
    process.start()
    child.close()
    try:
        if not pipe.poll(seconds):
            return None, {
                "message": "It took too long. Is there a loop that never ends?",
                "node": None,
            }
        kind, answer = pipe.recv()
    except (EOFError, OSError):
        return None, {"message": "Your code crashed the program that tried it.", "node": None}
    finally:
        process.terminate()
        process.join()
    return (answer, None) if kind == "ok" else (None, answer)
