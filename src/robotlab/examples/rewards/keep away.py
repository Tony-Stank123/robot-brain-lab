# Takes points away for being close to things. Useful together with the radar sensor and a world.

WEIGHT = -1.0


def reward(world):
    closest = world.distances.amin(dim=1)  # metres to the nearest thing, 4 at most
    return (0.6 - closest).clamp(min=0) / 0.6
