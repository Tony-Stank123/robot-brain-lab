"""Learning curves as vector pictures, ready for a paper or a slide."""

import json
from pathlib import Path

import numpy as np

from .runs import STEPS_PER_ROUND, load_config, read_rows
from .study import interval

# Checked for colour-blind readers on white. Every method also has its own dashes and a name.
COLOURS = ("#2a78d6", "#c2410c", "#1a7f5a", "#8b3fc7")
DASHES = ("-", "--", "-.", ":")


def plot(paths: list[Path], out: Path, metric: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["svg.hashsalt"] = "robotlab"  # the same numbers give the same file
    from matplotlib import pyplot

    groups = _curves(paths, metric)
    if len(groups) > len(COLOURS):
        raise ValueError(f"at most {len(COLOURS)} curves fit in one picture")
    figure, axes = pyplot.subplots(figsize=(6.5, 3.8), layout="constrained")
    for i, (name, curves) in enumerate(groups.items()):
        steps = sorted(set.intersection(*(set(c) for c in curves)))
        if not steps:
            raise ValueError(f"the runs of {name} have no steps in common")
        rows = [interval([c[s] for c in curves]) for s in steps]
        x, look = np.array(steps) / 1e6, {"color": COLOURS[i], "linewidth": 2}
        label = (
            f"{name} ({len(curves)} seeds)" if len(curves) > 1 else f"{name} (1 seed, exploratory)"
        )
        axes.plot(x, [r[0] for r in rows], DASHES[i], label=label, **look)
        if len(curves) > 1:
            low, high = [r[1] for r in rows], [r[2] for r in rows]
            axes.fill_between(x, low, high, color=COLOURS[i], alpha=0.15, linewidth=0)
    axes.set_xlabel("Practice (million steps)")
    axes.set_ylabel(metric or "Speed in the walking test (m/s)")
    if not metric:
        axes.axhspan(0.35, 0.65, color="0.93", zorder=0)
        axes.axhline(0.5, color="0.6", linewidth=1, zorder=1)
        axes.text(0.01, 0.5, "asked speed", color="0.35", fontsize=8, va="bottom",
                  transform=axes.get_yaxis_transform())  # fmt: skip
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False)
    if any(len(c) > 1 for c in groups.values()):
        axes.set_title("Mean and 95% confidence interval", fontsize=9, loc="left", color="0.35")
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=200, metadata={"Date": None} if out.suffix == ".svg" else None)
    pyplot.close(figure)


def _curves(paths: list[Path], metric: str) -> dict[str, list[dict[int, float]]]:
    """Name -> one {steps: value} for each seed."""
    results = paths[0] / "results.json"
    if not results.exists():
        return {p.name: [_curve(p, metric)] for p in paths}
    groups: dict[str, list[dict[int, float]]] = {}
    for entry in json.loads(results.read_text(encoding="utf8"))["entries"].values():
        if "curve" in entry:
            groups.setdefault(entry["method"], []).append(_curve(paths[0] / entry["run"], metric))
    if not groups:
        raise ValueError("this study has no finished runs yet")
    return groups


def _curve(run: Path, metric: str) -> dict[int, float]:
    if not metric:
        return {r["steps"]: r["speed"] for r in read_rows(run / "tests.jsonl")}
    config = load_config(run)
    rows = [r for r in read_rows(run / "metrics.jsonl") if metric in r and not r.get("warming_up")]
    if not rows:
        raise ValueError(f"'{metric}' was never logged in {run.name}")
    return {(r["round"] + 1) * config.robots * STEPS_PER_ROUND: r[metric] for r in rows}
