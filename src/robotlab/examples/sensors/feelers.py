"""All 16 beams of the range finder. The first points ahead, and the others follow anticlockwise."""

NAMES = [f"beam {i}" for i in range(16)]


def read(world):
    return world.distances / 4  # 0 is touching, 1 is clear for 4 metres
