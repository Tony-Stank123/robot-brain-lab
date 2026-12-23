# A reward gives points during practice, 50 times a second, for every robot at once.
# world has everything a sensor has, plus command (asked speed) and action (what the brain just did).

import torch

WEIGHT = 0.5  # points for a perfect moment. Below 0 makes it a penalty


def reward(world):
    lean = world.gravity[:, :2].square().sum(dim=1)
    return torch.exp(-lean / 0.05)  # 1 is level, and close to 0 is leaning a lot
