"""Start, pause, continue and look at training runs.

Everything the app knows about a run comes from the files in its folder. So runs started from the
command line show up too, and nothing is lost if the app closes.
"""

import dataclasses
import json
import multiprocessing as mp
import shutil
import signal
import threading
from pathlib import Path
from typing import Any

from .pack import MISSING, can_train
from .robots import load_robot
from .runs import (
    EXAMPLES,
    FLAG_SENSES,
    STEPS_PER_ROUND,
    ConfigError,
    TrainConfig,
    as_csv,
    load_config,
    new_run,
    read_rows,
    set_status,
    training_now,
)

ACTIVE = ("starting", "running", "pausing")


def _work(run: str, device: str, pipe) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the app decides when to stop, not Ctrl+C

    def should_pause() -> bool:
        try:
            return pipe.poll()
        except OSError:
            return True  # the app has gone: save and stop

    from .train import run_training

    try:
        run_training(Path(run), device, should_pause)
    except Exception:  # noqa: BLE001 - already recorded in the run folder
        raise SystemExit(1) from None


class TrainingJobs:
    def __init__(self, folder: Path, device: str = "cuda:0"):
        self.folder, self.device = Path(folder), device
        self._process: mp.process.BaseProcess | None = None
        self._pipe = None
        self._run: Path | None = None
        self._pausing = False
        self._busy = threading.Lock()

    # Doing things

    def start(self, config: TrainConfig) -> str:
        with self._busy:
            self._check_free()
            run = new_run(config, self.folder)
            self._launch(run)
            return run.name

    def resume(self, name: str) -> None:
        with self._busy:
            run = self._folder(name)
            self._check_free()
            if not self.detail(name)["can_continue"]:
                raise RuntimeError("This run has nothing left to continue.")
            set_status(run, "starting")
            self._launch(run)

    def pause(self, name: str) -> None:
        """Ask the training program to save and stop. It finishes the round it is on first."""
        if not self._alive() or self._run != self._folder(name):
            raise RuntimeError("This run isn't being trained by the app right now.")
        self._pausing = True
        self._pipe.send("pause")

    def delete(self, name: str) -> None:
        """Remove a run and all its brains for good."""
        with self._busy:
            run = self._folder(name)
            if run.parent == EXAMPLES:
                raise RuntimeError("The example comes with the app, so it stays.")
            if self._state(run)[0] in ACTIVE:
                raise RuntimeError("This run is still training. Pause it first.")
            shutil.rmtree(run)

    def close(self) -> None:
        """Save any training before the app closes."""
        if self._alive():
            self._pausing = True
            self._pipe.close()
            self._process.join(timeout=60)
            if self._process.is_alive():
                self._process.terminate()

    def _launch(self, run: Path) -> None:
        context = mp.get_context("spawn")
        self._pipe, child = context.Pipe()
        self._run, self._pausing = run, False
        self._process = context.Process(
            target=_work, args=(str(run), self.device, child), daemon=True
        )
        self._process.start()
        child.close()

    def _alive(self) -> bool:
        return self._process is not None and self._process.is_alive()

    def _check_free(self) -> None:
        if not can_train():
            raise RuntimeError(MISSING)
        busy = self._run.name if self._alive() else training_now(self.folder)
        if busy:
            raise RuntimeError(f"Another training run is already going: {busy}")

    # Looking at things

    def _folder(self, name: str) -> Path:
        """Only names that really are in the list, so a made-up name can't reach other folders."""
        return self._folders()[name]

    def _folders(self) -> dict[str, Path]:
        """Your own runs, newest first, and then the examples."""
        own = sorted((p.parent for p in self.folder.glob("*/config.json")), reverse=True)
        return {p.name: p for p in (*own, *sorted(EXAMPLES.iterdir()))}

    def _state(self, run: Path) -> tuple[str, str]:
        status = json.loads((run / "status.json").read_text(encoding="utf8"))
        state = status["state"]
        if state in ACTIVE:
            if self._alive() and self._run == run:
                return ("pausing", "") if self._pausing else (state, "")
            if training_now(self.folder) != run.name:
                return "interrupted", "Training stopped unexpectedly. Saved work is safe."
        return state, status["reason"]

    def list(self) -> list[dict[str, Any]]:
        runs = []
        for name in self._folders():
            try:
                d = self.detail(name)
            except (OSError, ValueError, KeyError, TypeError, ConfigError):
                continue  # half-written, damaged, or from another version
            runs.append(
                {k: v for k, v in d.items() if k not in ("progress", "tests", "checkpoints")}
            )
        return runs

    def detail(self, name: str) -> dict[str, Any]:
        run = self._folder(name)
        config = load_config(run)
        state, reason = self._state(run)
        per_round, minutes, progress = config.robots * STEPS_PER_ROUND, 0.0, []
        rows = read_rows(run / "metrics.jsonl")
        for row in rows:
            minutes += (row["Perf/collection_time"] + row["Perf/learning_time"]) / 60
            upright = row.get("Train/mean_episode_length")
            progress.append(
                {
                    "steps": (row["round"] + 1) * per_round,
                    "minutes": round(minutes, 3),
                    "score": None if row.get("warming_up") else row.get("Train/mean_reward"),
                    "upright": None if upright is None else upright / 50,
                    "reached": row.get("Flag/reached"),  # share of tries from the start
                    "seconds": row.get("Flag/seconds"),
                }
            )
        tests = read_rows(run / "tests.jsonl")
        checkpoints = sorted(
            int(p.stem.removeprefix("step_")) for p in (run / "checkpoints").glob("step_*.pt")
        )
        steps_done = progress[-1]["steps"] if progress else 0
        example = run.parent == EXAMPLES
        if example and tests[-1]["steps"] not in checkpoints:  # the pre-trained one, kept only once
            checkpoints.append(tests[-1]["steps"])
        return {
            "id": name,
            "example": example,
            "name": config.name,
            "robot": config.robot,
            "task": config.task,
            "flag": config.world.get("flag"),
            "seed": config.seed,
            "goals": config.goals,
            "instinct": config.instinct.get("name", ""),
            "sensors": [n for n, t in config.sensors.items() if t != FLAG_SENSES.get(n)],
            "rhythm": config.rhythm,
            "memory": config.memory,
            "real_senses": config.real_senses,
            "obstacles": len(config.world.get("objects", ())),
            "injury": config.injury,
            "start_from": config.start_from,
            "can_build_on": state not in ACTIVE and (run / "resume.pt").exists(),
            "state": state,
            "reason": reason,
            "steps_done": steps_done,
            "steps_total": config.rounds * per_round,
            "minutes": minutes,
            "steps_per_second": sum(r["Perf/total_fps"] for r in rows) / len(rows)
            if rows
            else None,
            "newest": checkpoints[-1] if checkpoints else None,
            "first_walk_steps": next((t["steps"] for t in tests if t["passed"]), None),
            "can_continue": state not in (*ACTIVE, "done") and (run / "resume.pt").exists(),
            "progress": progress,
            "tests": tests,
            "checkpoints": checkpoints,
        }

    def everything(self, name: str) -> dict[str, Any]:
        """All settings and every logged number of a run, thinned to at most 300 rows."""
        run = self._folder(name)
        rows = read_rows(run / "metrics.jsonl")
        config = load_config(run)
        per_round = config.robots * STEPS_PER_ROUND
        thin = rows[:: max(1, len(rows) // 300)]
        columns = list(dict.fromkeys(k for row in thin for k in row))
        manifest = run / "manifest.json"
        return {
            "id": name,
            "config": dataclasses.asdict(config),
            "manifest": json.loads(manifest.read_text("utf8")) if manifest.exists() else {},
            "steps": [(row["round"] + 1) * per_round for row in thin],
            "metrics": {
                c: [v if isinstance(v := row.get(c), (int, float)) else None for row in thin]
                for c in columns
                if c not in ("round", "warming_up")
            },
            "tests": read_rows(run / "tests.jsonl"),
        }

    def table(self, name: str) -> str:
        return as_csv(read_rows(self._folder(name) / "metrics.jsonl"))

    def config(self, name: str) -> TrainConfig:
        return load_config(self._folder(name))

    def is_example(self, name: str) -> bool:
        """It came with the app, so nobody trained it here."""
        return self._folder(name).parent == EXAMPLES

    def robot_of(self, name: str) -> str:
        return self.config(name).robot

    def brain_file(self, name: str, steps: int) -> Path:
        run = self._folder(name)
        path = run / "checkpoints" / f"step_{int(steps):010d}.pt"
        if path.exists():
            return path
        if run.parent == EXAMPLES and steps == read_rows(run / "tests.jsonl")[-1]["steps"]:
            return load_robot(self.robot_of(name)).pretrained_path
        raise KeyError(steps)
