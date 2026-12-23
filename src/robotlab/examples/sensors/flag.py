"""Where the flag is: which way, and how far. Place one in the World screen."""

import torch

NAMES = ["ahead", "left", "distance"]


def read(world):
    flag = world.flag  # metres ahead, and metres to the left
    far = flag.norm(dim=1, keepdim=True)
    return torch.cat([flag / far.clamp(min=0.01), far.clamp(max=10) / 10], dim=1)
