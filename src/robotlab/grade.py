"""Give every saved brain of a run the real walking test. Runs beside training as its own program."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from .evaluate import evaluate, evaluate_flag, suite_for
from .learned import LearnedBrain
from .runs import read_rows, training_now
from .worlds import World


def grade_new(run: Path) -> int:
    """Test brains that have no result yet, oldest first. Returns how many it tested."""
    results = run / "tests.jsonl"
    done = {r["steps"] for r in read_rows(results)}
    waiting = [p for p in sorted((run / "checkpoints").glob("step_*.pt")) if _steps(p) not in done]
    for path in waiting:
        brain = LearnedBrain.load(path)
        if brain.seeks_flag:
            row = {"steps": _steps(path)} | flag_row(brain)
            with results.open("a", encoding="utf8") as f:
                f.write(json.dumps(row) + "\n")
            continue
        suite = suite_for(brain.info["robot"])
        report = evaluate(brain, brain.info["robot"], suite)
        row = {
            "steps": _steps(path),
            "suite": suite.name,
            "successes": report.successes,
            "trials": len(report.trials),
            "falls": sum(t.fell for t in report.trials),
            "speed": float(np.mean([t.speed for t in report.trials])),
            "problems": report.problems,
            "passed": report.passed,
        }
        with results.open("a", encoding="utf8") as f:
            f.write(json.dumps(row) + "\n")
    return len(waiting)


def flag_row(brain: LearnedBrain) -> dict:
    report = evaluate_flag(brain, brain.info["robot"], World.from_dict(brain.info["world"]))
    return {
        "suite": report.suite,
        "successes": report.successes,
        "trials": len(report.trials),
        "falls": sum(t.fell for t in report.trials),
        "seconds": report.seconds,
        "problems": [],
        "passed": report.passed,
    }


def _steps(path: Path) -> int:
    return int(path.stem.removeprefix("step_"))


def main(run: Path) -> None:
    import torch

    torch.set_num_threads(1)
    while True:
        training = training_now(run.parent) == run.name
        if not grade_new(run) and not training:
            return
        time.sleep(1)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
