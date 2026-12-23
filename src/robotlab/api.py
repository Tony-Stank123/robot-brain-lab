"""Everything the app can do, from Python. docs/LAB.md has examples.

Put your own script's work under `if __name__ == "__main__":`. Windows starts training in a new
Python program, which reads your script again.
"""

from .deploy import deploy
from .evaluate import evaluate, evaluate_flag
from .library import open_brain
from .plot import plot
from .robots import load_robot
from .runs import ConfigError, TrainConfig
from .simulation import Simulation
from .study import Study, run_study, summary, table
from .torture import torture
from .worlds import Object, World

__all__ = [
    "ConfigError",
    "Object",
    "Simulation",
    "Study",
    "TrainConfig",
    "World",
    "deploy",
    "evaluate",
    "evaluate_flag",
    "load_robot",
    "open_brain",
    "plot",
    "run_study",
    "summary",
    "table",
    "torture",
    "train",
]


def train(config: TrainConfig, folder="runs", device: str = "cuda:0"):
    """Train one brain and return its run folder. The newest brain in it is `brain.pt`."""
    from pathlib import Path

    from .train import train as run_training  # slow to load, and only needed here

    return run_training(config, Path(folder), device)
