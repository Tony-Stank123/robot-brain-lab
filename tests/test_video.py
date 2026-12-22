import numpy as np

from robotlab.brains import StandBrain
from robotlab.physics import physics_hash
from robotlab.simulation import Simulation
from robotlab.video import SIZE, Camera


def test_camera_shows_the_robot_without_changing_the_physics():
    sim = Simulation("unitree_go1", StandBrain(12))
    before = physics_hash(sim.model)
    camera = Camera(sim)
    picture = camera.picture(sim)
    camera.close()
    assert picture.shape == (SIZE[1], SIZE[0], 3)
    middle = picture[SIZE[1] // 3 : 2 * SIZE[1] // 3, SIZE[0] // 3 : 2 * SIZE[0] // 3].astype(int)
    orange = (middle[..., 0] - middle[..., 2] > 60).sum()  # the thighs
    assert orange > 200
    assert np.ptp(picture) > 100
    assert physics_hash(sim.model) == before
