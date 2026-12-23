"""Runs torture tests for the app, one at a time, in a program of their own."""

import contextlib
import json
import multiprocessing as mp
import threading
from pathlib import Path

from .runs import write_json


def _work(brain: dict, robot: str, pipe) -> None:
    import torch

    from .library import open_brain
    from .torture import torture

    torch.set_num_threads(1)
    try:
        loaded = open_brain(brain["path"], robot)
        result = torture(loaded, robot, lambda done, of: pipe.send(("progress", done / of)))
        pipe.send(("done", result))
    except Exception as e:  # noqa: BLE001 - a brain can contain anything, and the app must know
        pipe.send(("failed", f"{type(e).__name__}: {e}"))


class TortureDesk:
    """Remembers results in `torture.json`, so a trained brain is only tested once."""

    LIMIT = 180.0  # seconds without any progress

    def __init__(self, folder: Path):
        self._file = Path(folder) / "torture.json"
        self._results: dict[str, dict] = {}
        with contextlib.suppress(OSError, ValueError):
            self._results = json.loads(self._file.read_text(encoding="utf8"))
        self._waiting: list[tuple[str, dict, str]] = []
        self._now: tuple[str, float] | None = None
        self._process = None
        self._too_late: set[str] = set()  # brains that changed while their test was running
        self._closed = False
        self._lock = threading.Lock()

    @staticmethod
    def key(id: str, robot: str) -> str:
        return f"{robot}:{id}"

    def add(self, id: str, brain: dict, robot: str) -> None:
        with self._lock:
            key = self.key(id, robot)
            busy = self._now and self._now[0] == key or any(w[0] == key for w in self._waiting)
            known = self._results.get(key)
            if busy or (known and "error" not in known and id != "stand" and "/" in id):
                return
            self._waiting.append((key, brain, robot))
            if self._now is None:
                self._now = (key, 0.0)
                threading.Thread(target=self._run, daemon=True).start()

    def changed(self, id: str) -> None:
        """This brain is no longer the one that was tested, so its score is an old one."""
        with self._lock:
            for key in self._of(id):
                self._results[key]["changed"] = True
            if self._now and self._now[0].partition(":")[2] == id:
                self._too_late.add(self._now[0])
            self._save()

    def forget(self, id: str) -> None:
        with self._lock:
            for key in self._of(id):
                del self._results[key]
            self._save()

    def _of(self, id: str) -> list[str]:
        return [key for key in self._results if key.partition(":")[2] == id]

    def _save(self) -> None:
        if not self._closed:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            write_json(self._file, self._results)

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._closed or not self._waiting:
                    self._now = None
                    return
                key, brain, robot = self._waiting.pop(0)
                self._now = (key, 0.0)
                self._too_late.discard(key)
                context = mp.get_context("spawn")
                pipe, child = context.Pipe(duplex=False)
                self._process = context.Process(
                    target=_work, args=(brain, robot, child), daemon=True
                )
                self._process.start()
                child.close()
            result = {"error": "The test stopped unexpectedly."}
            try:
                while pipe.poll(self.LIMIT):
                    kind, value = pipe.recv()
                    if kind == "progress":
                        self._now = (key, value)
                        continue
                    result = value if kind == "done" else {"error": value}
                    break
                else:
                    result = {"error": "The brain took too long to answer."}
            except (EOFError, OSError):
                pass
            self._process.terminate()
            self._process.join()
            with self._lock:
                self._results[key] = result | ({"changed": True} if key in self._too_late else {})
                self._save()

    def state(self) -> dict:
        with self._lock:
            now = self._now
            return {
                "running": {"id": now[0], "progress": now[1]} if now else None,
                "waiting": [w[0] for w in self._waiting],
                "results": self._results,
            }

    def close(self) -> None:
        with self._lock:
            self._closed, self._waiting = True, []
            if self._process and self._process.is_alive():
                self._process.terminate()
