"""Which feet or wheels touch the ground. 1 is down and 0 is in the air."""

NAMES = ["front right", "front left", "rear right", "rear left"]


def read(world):
    return world.feet_down
