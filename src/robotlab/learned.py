"""A trained neural network as a brain, and the file it is saved in."""

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from .brains import Observation
from .programs import CodeBrain, Sensor
from .runs import FLAG_SENSES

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

SENSE_WORDS = {
    "body_velocity": "How fast the body moves",
    "body_rotation": "How fast it turns and tips",
    "gravity": "Which way is down",
    "joint_positions": "The angle of every joint",
    "joint_speeds": "The speed of every joint",
    "last_action": "What it did last",
    "command": "What you ask for",
    "height_error": "How far it is from the height you ask",
    "memory": "What it felt just before",
    "rhythm": "A steady beat",
    "instinct": "What its instinct wants to do",
    "flag": "Where the flag is",
    "feelers": "How much room there is all around",
}

FORMAT = "robotlab/brain"
FORMAT_VERSION = 1
EPSILON = 1e-2  # RSL-RL adds this to the spread when it rescales the senses


STEP = 0.02  # seconds between decisions
STRONGEST = 5.0  # a hybrid's combined action never goes past this


class Extras:
    """What a brain has besides its network: a memory, a rhythm clock, your sensors, and an instinct.

    Playing and training both use this class, so they can't drift apart. The network feels the extra
    senses after the ordinary ones. With an instinct, it only gives a correction:
    action = clip(instinct + scale * correction).
    """

    def __init__(self, motors: int, settings: dict[str, Any] | None = None):
        """`settings` is plain data, because it is saved inside the brain file."""
        s = settings or {}
        self.settings = s
        self.rhythm = float(s.get("rhythm", 0.0))
        memory = s.get("memory") or {"moments": 0, "senses": {}}
        self.moments = int(memory["moments"])  # past moments it still feels, newest first
        self._remembered: dict[str, int] = memory["senses"]
        self._past: Tensor | None = None
        self.sensors = tuple(Sensor(n, text) for n, text in s.get("sensors", {}).items())
        self.scale = float(s.get("scale", 0.5))
        self.instinct: CodeBrain | None = None
        if given := s.get("instinct"):
            own = [Sensor(n, text) for n, text in given.get("sensors", {}).items()]
            self.instinct = CodeBrain(given["code"], motors, given.get("name", "the instinct"), own)
        self.motors = motors
        self.clipped = 0.0  # share of motor commands that hit the limit in the last decision
        self._phase: Tensor | None = None
        self._base: Tensor | None = None

    @property
    def all_sensors(self) -> tuple[Sensor, ...]:
        """The network's sensors, then any that only the instinct uses."""
        known = {s.name for s in self.sensors}
        own = self.instinct.sensors if self.instinct else ()
        return (*self.sensors, *(s for s in own if s.name not in known))

    @property
    def sizes(self) -> dict[str, int]:
        sizes = {s.name: s.size for s in self.sensors}
        if self.moments:
            sizes["memory"] = self.moments * sum(self._remembered.values())
        if self.rhythm:
            sizes["rhythm"] = 2
        if self.instinct:
            sizes["instinct"] = self.motors
        return sizes

    def reset(self, env_ids: Tensor | None = None) -> None:
        if env_ids is None:
            self._phase = self._past = None
        else:
            for kept in (self._phase, self._past):
                if kept is not None:
                    kept[env_ids] = 0
        if self.instinct:
            self.instinct.reset(env_ids)

    def feel(self, senses: Observation) -> Observation:
        """Call once per decision. `senses` must already hold what the sensors measured."""
        extra = {s.name: senses[s.name] for s in self.sensors}
        some = senses["gravity"]
        if self.moments:
            now = torch.cat([senses[name] for name in self._remembered], dim=1)
            if self._past is None:
                self._past = now.new_zeros(len(now), self.moments, now.shape[1])
            extra["memory"] = self._past.flatten(1)
            self._past = torch.cat([now[:, None], self._past[:, :-1]], dim=1)
        if self.rhythm:
            if self._phase is None:
                self._phase = torch.zeros(some.shape[0], device=some.device)
            angle = 2 * torch.pi * self._phase
            extra["rhythm"] = torch.stack([torch.sin(angle), torch.cos(angle)], dim=1)
            self._phase = (self._phase + self.rhythm * STEP) % 1
        if self.instinct:
            self._base = self.instinct.act(senses).clamp(-STRONGEST, STRONGEST)
            extra["instinct"] = self._base
        return extra

    def combine(self, output: Tensor) -> Tensor:
        """Turn what the network says into what the motors get."""
        if self.instinct is None:
            return output
        action = self._base + self.scale * output
        self.clipped = (action.abs() > STRONGEST).float().mean()
        return action.clamp(-STRONGEST, STRONGEST)


def brain_from_actor(
    actor: dict[str, Tensor],
    senses: dict[str, int] | None = None,
    extras: dict[str, Any] | None = None,
    **info: Any,
) -> dict[str, Any]:
    """Turn the network saved by the PPO library into our brain file contents."""
    layers = []
    while f"mlp.{2 * len(layers)}.weight" in actor:
        name = f"mlp.{2 * len(layers)}"
        layers.append({k: actor[f"{name}.{k}"].detach().cpu().clone() for k in ("weight", "bias")})
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "senses": dict(senses or SENSES),
        "extras": extras or {},
        "activation": "elu",
        "mean": actor["obs_normalizer._mean"].detach().cpu().clone(),
        "spread": actor["obs_normalizer._std"].detach().cpu().clone() + EPSILON,
        "layers": layers,
        "info": info,
    }


def read_brain(path: Path) -> dict[str, Any]:
    """Open a brain file without running anything in it."""
    try:
        # weights_only refuses files that try to run code while being opened.
        contents = torch.load(path, map_location="cpu", weights_only=True)
        ok = contents["format"] == FORMAT and contents["format_version"] == FORMAT_VERSION
    except FileNotFoundError:
        raise
    except Exception as e:
        raise ValueError(f"{Path(path).name} is not a Robot Brain Lab brain file.") from e
    if not ok:
        raise ValueError(f"{Path(path).name} is not a Robot Brain Lab brain this version can open.")
    return contents


def brain_about(path: Path) -> dict[str, Any]:
    """Which machine a brain file is for, and whether it carries code. Runs nothing."""
    contents = read_brain(path)
    extras = contents.get("extras") or {}
    sensors = extras.get("sensors") or {}
    strange = any(text != FLAG_SENSES.get(name) for name, text in sensors.items())
    code = bool(strange or extras.get("instinct"))
    info = contents["info"]
    return {
        "robot": info.get("robot", "unitree_go1"),
        "code": code,
        "task": info.get("task", "steer"),
    }


def graft(contents: dict[str, Any], senses: dict[str, int]) -> dict[str, Any]:
    """Give a brain other senses. It ignores the new ones completely until training teaches it to listen."""
    old = dict(
        zip(
            contents["senses"],
            torch.arange(contents["mean"].shape[1]).split(list(contents["senses"].values())),
            strict=True,
        )
    )
    first, *others = contents["layers"]
    total = sum(senses.values())
    mean, spread = torch.zeros(1, total), torch.ones(1, total)
    weight = torch.zeros(first["weight"].shape[0], total)
    for name, new in zip(senses, torch.arange(total).split(list(senses.values())), strict=True):
        if name in old and len(old[name]) == len(new):
            mean[:, new] = contents["mean"][:, old[name]]
            spread[:, new] = contents["spread"][:, old[name]]
            weight[:, new] = first["weight"][:, old[name]]
    layers = [{"weight": weight, "bias": first["bias"].clone()}, *others]
    return contents | {"senses": dict(senses), "mean": mean, "spread": spread, "layers": layers}


class LearnedBrain:
    """A small neural network, perhaps with an instinct, a rhythm clock and sensors of your own."""

    def __init__(self, contents: dict[str, Any]):
        self._contents = contents
        self.info: dict[str, Any] = contents["info"]
        self.seeks_flag = self.info.get("task") == "flag"
        self._mean, self._spread = contents["mean"], contents["spread"]
        modules: list[nn.Module] = []
        for layer in contents["layers"]:
            outputs, inputs = layer["weight"].shape
            linear = nn.Linear(inputs, outputs)
            linear.load_state_dict(layer)
            modules += [linear, nn.ELU()]
        self._network = nn.Sequential(*modules[:-1]).requires_grad_(False)
        self.senses: dict[str, int] = contents["senses"]
        motors = contents["layers"][-1]["weight"].shape[0]
        self.extras = Extras(motors, contents.get("extras"))
        self.sensors = self.extras.all_sensors

    @property
    def has_code(self) -> bool:
        """True if the file carries Python that runs when the brain is used."""
        ours = all(s.text == FLAG_SENSES.get(s.name) for s in self.sensors)
        return bool(not ours or self.extras.instinct)

    def reset(self, env_ids: Tensor | None = None) -> None:
        self.extras.reset(env_ids)

    def act(self, obs: Observation) -> Tensor:
        obs = {**obs, **self.extras.feel(obs)}
        senses = torch.cat([obs[name] for name in self.senses], dim=1)
        return self.extras.combine(self._network((senses - self._mean) / self._spread))

    def save(self, path: Path) -> None:
        torch.save(self._contents, path)

    @classmethod
    def load(cls, path: Path) -> "LearnedBrain":
        """This runs the Python of its sensors and instinct, if it has any."""
        return cls(read_brain(path))
