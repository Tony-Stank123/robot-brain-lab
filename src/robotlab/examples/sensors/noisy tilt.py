"""How far it leans, measured badly on purpose, like a cheap real sensor."""

import torch

NAMES = ["lean forward", "lean left"]
NOISE = 0.05  # try a bigger number and see when your brain stops coping


def read(world):
    lean = world.gravity[:, :2]
    return lean + NOISE * torch.randn_like(lean)
