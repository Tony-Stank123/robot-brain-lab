"""Compare ways of making a brain, fairly: same steps, same seeds, same tests.

A study is a settings file. Every method is trained once per seed, one after another, and then all of
them take the same tests. It can be stopped at any time, and goes on where it was when started again.
"""

import dataclasses
import json
import math
import multiprocessing as mp
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .designs import design_brain, read_design
from .evaluate import run_trial, suite_for
from .grade import grade_new
from .learned import LearnedBrain
from .runs import (
    ConfigError,
    TrainConfig,
    TrainingLock,
    filled_in,
    read_rows,
    write_json,
)
from .simulation import Simulation

STUDIES = Path("runs") / "studies"
# What is measured: name -> (words for a table, True if less is better)
MEASURES = {
    "steps_to_walk": ("Practice before it first passed the walking test (steps)", True),
    "success": ("Kept the asked speed without falling (share of trials)", False),
    "speed_error": ("Speed error (m/s)", True),
    "falls": ("Falls (share of trials)", True),
    "work_per_metre": ("Motor work (joules per metre)", True),
    "recovery": ("Time to recover from a shove (s)", True),
    "shove_survival": ("Kept going after a shove (share)", False),
    "limp_success": ("With a limp leg: kept the asked speed without falling", False),
    "limp_speed_error": ("With a limp leg: speed error (m/s)", True),
    "limp_falls": ("With a limp leg: falls", True),
    "retrained_success": (
        "After practice with limp legs: kept the asked speed without falling",
        False,
    ),
    "retrained_speed_error": ("After practice with limp legs: speed error (m/s)", True),
    "retrained_falls": ("After practice with limp legs: falls", True),
}


@dataclass(frozen=True)
class Method:
    name: str
    config: TrainConfig | None = None  # None: a design that is only tested
    design: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Study:
    name: str
    seeds: tuple[int, ...]
    methods: tuple[Method, ...]
    retrain: dict[str, Any] = field(default_factory=dict)  # practice afterwards, such as an injury

    @classmethod
    def load(cls, path: str | Path) -> "Study":
        path = Path(path)
        try:
            d = tomllib.loads(path.read_text(encoding="utf8"))
            methods = []
            for name, settings in d["methods"].items():
                if "only" in settings:
                    design = read_design(path.parent / settings["only"])
                    methods.append(Method(name, design=design))
                else:
                    values = {**d.get("base", {}), **settings, "name": name}
                    methods.append(Method(name, TrainConfig(**filled_in(values, path.parent))))
            return cls(d["name"], tuple(d["seeds"]), tuple(methods), d.get("retrain", {}))
        except (OSError, tomllib.TOMLDecodeError, KeyError, TypeError) as e:
            raise ConfigError(f"Can't use {path}: {type(e).__name__} {e}") from e


def measure(brain, robot: str) -> dict[str, Any]:
    """Every measure for one finished brain. The dog's four legs are made limp in turn."""
    suite = suite_for(robot)
    sim = Simulation(robot, brain)

    def trials(limb: str = "") -> list:
        sim.heal()
        if limb:
            sim.set_strength(limb, 0)
        return [run_trial(sim, suite, i) for i in range(suite.trials)]

    def judge(found: list, name: str = "") -> dict[str, float]:
        asked = suite.command[0]
        return {
            f"{name}success": float(np.mean([suite.passes(t) for t in found])),
            f"{name}speed_error": float(np.mean([abs(t.speed - asked) for t in found])),
            f"{name}falls": float(np.mean([t.fell for t in found])),
        }

    healthy = trials()
    work = [t.work_per_metre for t in healthy if math.isfinite(t.work_per_metre) and not t.fell]
    limbs = {limb: trials(limb) for limb in sim.robot.limbs}
    sim.heal()
    return {
        **judge(healthy),
        "work_per_metre": float(np.mean(work)) if work else None,
        **judge([t for found in limbs.values() for t in found], "limp_"),
        "limbs": {limb: judge(found) for limb, found in limbs.items()},
        **_shoves(sim, suite),
    }


def _shoves(sim: Simulation, suite) -> dict[str, Any]:
    from .torture import Challenge, _try

    kept, times = [], []
    for speed in (1.0, 1.5):
        push = Challenge("", "", lambda s, t, v=speed: s.shove(v * (-1) ** t))
        for trial in range(suite.trials):
            _, ok, seconds = _try(sim, push, trial)
            kept.append(ok)
            if seconds is not None:
                times.append(seconds)
    return {
        "shove_survival": float(np.mean(kept)),
        "recovery": float(np.mean(times)) if times else None,
    }


def _child(run: str, device: str) -> None:
    from .train import run_training

    run_training(Path(run), device)


def _train(config: TrainConfig, folder: Path, run: str | None, device: str, note) -> Path:
    """Train in a program of its own, so nothing is left behind in memory."""
    from .runs import new_run

    path = folder / run if run and (folder / run).exists() else new_run(config, folder)
    note(path.name)
    if json.loads((path / "status.json").read_text(encoding="utf8"))["state"] != "done":
        process = mp.get_context("spawn").Process(target=_child, args=(str(path), device))
        process.start()
        try:
            process.join()
        except KeyboardInterrupt:
            process.join()
            raise
        if process.exitcode:
            reason = json.loads((path / "status.json").read_text(encoding="utf8"))["reason"]
            raise RuntimeError(f"{path.name} failed: {reason}")
    saved = len(list((path / "checkpoints").glob("step_*.pt")))
    for _ in range(300):  # its own tests run beside the training and may need a moment more
        if len(read_rows(path / "tests.jsonl")) >= saved:
            break
        time.sleep(1)
    else:
        grade_new(path)
    return path


def run_study(
    study: Study,
    folder: Path = STUDIES,
    device: str = "cuda:0",
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Do whatever is still missing, and return all results. Results are saved after every step."""
    home = Path(folder) / study.name
    home.mkdir(parents=True, exist_ok=True)
    saved = home / "results.json"
    done: dict[str, Any] = json.loads(saved.read_text("utf8")) if saved.exists() else {}
    settings = {
        "name": study.name,
        "seeds": list(study.seeds),
        "methods": {
            m.name: dataclasses.asdict(m.config) if m.config else {"only": m.design["name"]}
            for m in study.methods
        },
        "retrain": study.retrain,
    }
    if done.get("settings") not in (None, json.loads(json.dumps(settings))):
        raise ConfigError(
            f"The settings of '{study.name}' changed after it was started. Give it a new name instead."
        )
    done["settings"] = settings
    entries = done.setdefault("entries", {})

    def save() -> None:
        write_json(saved, done)

    save()
    with TrainingLock(Path(folder).parent, f"the study '{study.name}'"):
        for method in study.methods:
            if method.config is None and method.name not in entries:
                say(f"Testing {method.name}")
                robot = method.design["robot"]
                entries[method.name] = {
                    "method": method.name,
                    "seed": None,
                    **measure(design_brain(method.design), robot),
                }
                save()
        for i, seed in enumerate(study.seeds):
            learned = [m for m in study.methods if m.config]
            for method in learned if i % 2 == 0 else learned[::-1]:  # take turns at going first
                entry = entries.setdefault(
                    f"{method.name}/{seed}", {"method": method.name, "seed": seed}
                )
                config = dataclasses.replace(method.config, seed=seed)
                _one(entry, config, study.retrain, home, device, say, save)
    return done


def _one(entry, config: TrainConfig, retrain, home: Path, device: str, say, save) -> None:
    def note(key: str) -> Callable[[str], None]:
        def remember(name: str) -> None:
            entry[key] = name
            save()

        return remember

    title = f"{entry['method']}, seed {entry['seed']}"
    if "success" not in entry:
        say(f"Training {title}")
        run = _train(config, home, entry.get("run"), device, note("run"))
        tests = sorted(read_rows(run / "tests.jsonl"), key=lambda t: t["steps"])
        entry["steps_to_walk"] = next((t["steps"] for t in tests if t["passed"]), None)
        entry["curve"] = [[t["steps"], t["successes"] / t["trials"], t["speed"]] for t in tests]
        entry |= measure(LearnedBrain.load(run / "brain.pt"), config.robot)
        save()
    if retrain and "retrained_success" not in entry:
        say(f"Retraining {title}")
        more = dataclasses.replace(
            config, name=f"{config.name}-again", start_from=entry["run"], **retrain
        )
        run = _train(more, home, entry.get("again"), device, note("again"))
        after = measure(LearnedBrain.load(run / "brain.pt"), config.robot)
        for name in ("success", "speed_error", "falls"):
            entry[f"retrained_{name}"] = after[f"limp_{name}"]
        entry["retrained"] = after
        save()


# Statistics


def interval(values: list[float]) -> tuple[float, float, float]:
    """Mean, and the 95% confidence interval of the mean (Student's t)."""
    from scipy import stats

    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    if len(x) < 2:
        return mean, math.nan, math.nan
    half = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return mean, mean - half, mean + half


def summary(done: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per measure: each method's mean, and learned methods compared seed by seed."""
    entries = [e for e in done.get("entries", {}).values() if "success" in e]
    methods = list(done["settings"]["methods"])
    rows = []
    for name, (words, less) in MEASURES.items():
        row = {"measure": name, "words": words, "less_is_better": less, "methods": {}, "pairs": []}
        found = {}
        for m in methods:
            mine = {e["seed"]: e[name] for e in entries if e["method"] == m and name in e}
            found[m] = {s: v for s, v in mine.items() if v is not None}
            if mine:
                cell = {"seeds": len(mine), "never": len(mine) - len(found[m])}
                if found[m]:
                    mean, low, high = interval(list(found[m].values()))
                    cell |= {"mean": mean, "low": _known(low), "high": _known(high)}
                row["methods"][m] = cell
        trained = [m for m in methods if None not in found[m]]
        for i, a in enumerate(trained):
            for b in trained[i + 1 :]:
                both = sorted(found[a].keys() & found[b].keys())
                if len(both) >= 2:
                    mean, low, high = interval([found[b][s] - found[a][s] for s in both])
                    clear = low > 0 or high < 0
                    better = (b if (mean < 0) == less else a) if clear else None
                    row["pairs"].append(
                        {"first": a, "second": b, "difference": mean, "low": low, "high": high,
                         "seeds": len(both), "clearly_better": better}
                    )  # fmt: skip
        if row["methods"]:
            rows.append(row)
    return rows


def _known(x: float) -> float | None:
    return x if math.isfinite(x) else None


def table(done: dict[str, Any]) -> str:
    """The summary as Markdown."""
    methods = list(done["settings"]["methods"])
    lines = [f"| Measure | {' | '.join(methods)} |", "|---" * (len(methods) + 1) + "|"]
    for row in summary(done):
        cells = []
        for m in methods:
            c = row["methods"].get(m)
            if c is None:
                cells.append("n/a")
                continue
            missing = "n/a" if row["measure"] == "work_per_metre" else "never"
            text = missing if "mean" not in c else _number(c["mean"])
            if c.get("low") is not None:
                text += f" ({_number(c['low'])} to {_number(c['high'])})"
            if c["never"] and "mean" in c:
                text += f", never in {c['never']} of {c['seeds']}"
            cells.append(text)
        lines.append(f"| {row['words']} | {' | '.join(cells)} |")
    return "\n".join(lines)


def _number(x: float) -> str:
    return f"{x / 1e6:.1f}M" if abs(x) >= 1e5 else f"{x:.2f}" if abs(x) < 100 else f"{x:.0f}"


def all_studies(folder: Path = STUDIES) -> list[dict[str, Any]]:
    """Every study with its results so far, newest first."""
    found = []
    files = sorted(folder.glob("*/results.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    for file in files:
        try:
            done = json.loads(file.read_text(encoding="utf8"))
            s = done["settings"]
            learned = [m for m, c in s["methods"].items() if "only" not in c]
            last = "retrained_success" if s["retrain"] else "success"
            finished = [e for e in done["entries"].values() if e["seed"] is not None and last in e]
            found.append(
                {
                    "name": s["name"],
                    "methods": list(s["methods"]),
                    "seeds": s["seeds"],
                    "finished": len(finished),
                    "total": len(learned) * len(s["seeds"]),
                    "rows": summary(done),
                    "curves": {k: e["curve"] for k, e in done["entries"].items() if "curve" in e},
                }
            )
        except (OSError, ValueError, KeyError):
            continue  # being written, or from another version
    return found
