"""How much room there is ahead, to the left and to the right.

The machine has 16 invisible beams going out all around it, up to 4 metres. The first points ahead and
the others follow anticlockwise, 22.5 degrees apart.
"""

import torch

NAMES = ["ahead", "left", "right"]


def read(world):
    beams = world.distances
    ahead = beams[:, [15, 0, 1]].amin(dim=1)
    left = beams[:, [3, 4, 5]].amin(dim=1)
    right = beams[:, [11, 12, 13]].amin(dim=1)
    return torch.stack([ahead, left, right], dim=1) / 4  # 0 is touching, 1 is clear for 4 metres
