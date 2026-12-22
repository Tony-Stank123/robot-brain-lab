"""A trained neural network as a brain, and the file it is saved in."""

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from .brains import Observation

# What the network senses, in the order training feeds it in, with the size of each.
SENSES = {
    "body_velocity": 3,
    "body_rotation": 3,
    "gravity": 3,
    "joint_positions": 12,
    "joint_speeds": 12,
    "last_action": 12,
    "command": 3,
}

FORMAT = "robotlab/brain"
FORMAT_VERSION = 1
_EPSILON = 1e-2  # RSL-RL adds this to the spread when it rescales the senses


def brain_from_actor(actor: dict[str, Tensor], **info: Any) -> dict[str, Any]:
    """Turn the network saved by the PPO library into our brain file contents."""
    layers = []
    while f"mlp.{2 * len(layers)}.weight" in actor:
        name = f"mlp.{2 * len(layers)}"
        layers.append({k: actor[f"{name}.{k}"].detach().cpu().clone() for k in ("weight", "bias")})
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "senses": dict(SENSES),
        "activation": "elu",
        "mean": actor["obs_normalizer._mean"].detach().cpu().clone(),
        "spread": actor["obs_normalizer._std"].detach().cpu().clone() + _EPSILON,
        "layers": layers,
        "info": info,
    }


class LearnedBrain:
    """A small neural network. It has no memory, so reset() has nothing to forget."""

    def __init__(self, contents: dict[str, Any]):
        self._contents = contents
        self.info: dict[str, Any] = contents["info"]
        self._mean, self._spread = contents["mean"], contents["spread"]
        modules: list[nn.Module] = []
        for layer in contents["layers"]:
            outputs, inputs = layer["weight"].shape
            linear = nn.Linear(inputs, outputs)
            linear.load_state_dict(layer)
            modules += [linear, nn.ELU()]
        self._network = nn.Sequential(*modules[:-1]).requires_grad_(False)

    def reset(self, env_ids: Tensor | None = None) -> None:
        pass

    def act(self, obs: Observation) -> Tensor:
        senses = torch.cat([obs[name] for name in self._contents["senses"]], dim=1)
        return self._network((senses - self._mean) / self._spread)

    def save(self, path: Path) -> None:
        torch.save(self._contents, path)

    @classmethod
    def load(cls, path: Path) -> "LearnedBrain":
        try:
            # weights_only refuses files that try to run code while being opened.
            contents = torch.load(path, map_location="cpu", weights_only=True)
            ok = contents["format"] == FORMAT and contents["format_version"] == FORMAT_VERSION
            if ok:
                return cls(contents)
        except FileNotFoundError:
            raise
        except Exception as e:
            raise ValueError(f"{Path(path).name} is not a Robot Brain Lab brain file.") from e
        raise ValueError(f"{Path(path).name} is not a Robot Brain Lab brain this version can open.")
