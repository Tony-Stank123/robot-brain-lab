"""Record a trial as a video, using MuJoCo's own renderer."""

from pathlib import Path

import mujoco
import numpy as np

from .brains import Brain
from .evaluate import Suite, Trial, run_trial
from .simulation import Simulation

SIZE = (960, 540)
COLOURS = {
    "trunk": (0.93, 0.89, 0.78),
    "hip": (0.2, 0.22, 0.3),
    "thigh": (0.96, 0.68, 0.15),
    "calf": (0.55, 0.6, 0.75),
}


class Camera:
    """Follows the robot from the side. Stripes every half metre show that it really moves."""

    def __init__(self, sim: Simulation):
        sim.model.vis.global_.offwidth, sim.model.vis.global_.offheight = SIZE
        sim.model.vis.headlight.ambient[:] = 0.45
        sim.model.vis.headlight.diffuse[:] = 0.5
        for geom in range(sim.model.ngeom):  # looks only: nothing here changes the physics
            body = sim.model.body(sim.model.geom_bodyid[geom]).name
            colour = next((c for part, c in COLOURS.items() if part in body), None)
            if colour:
                sim.model.geom_matid[geom] = -1
                sim.model.geom_rgba[geom] = (*colour, 1)
        self._renderer = mujoco.Renderer(sim.model, SIZE[1], SIZE[0])
        self._view = mujoco.MjvCamera()
        self._view.distance, self._view.elevation = 1.5, -12
        self._options = mujoco.MjvOption()

    def picture(self, sim: Simulation) -> np.ndarray:
        x, y, _ = sim.data.xpos[sim.trunk]
        forward = sim.data.xmat[sim.trunk].reshape(3, 3)[:, 0]
        self._view.lookat[:] = x, y, 0.2
        self._view.azimuth = np.degrees(np.arctan2(forward[1], forward[0])) + 90
        self._renderer.update_scene(sim.data, self._view, self._options)
        scene = self._renderer.scene
        for i in range(-6, 7):
            for axis in (0, 1):
                centre, half = np.array([x, y, 0.0]), np.array([4.0, 4.0, 0.001])
                centre[axis], half[axis] = (round((x, y)[axis] * 2) + i) / 2, 0.006
                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_BOX,
                    half,
                    centre,
                    np.eye(3).ravel(),
                    np.array([0.9, 0.9, 0.7, 1], dtype=np.float32),
                )
                scene.ngeom += 1
        return self._renderer.render()

    def close(self) -> None:
        self._renderer.close()


def record(brain: Brain, robot: str, suite: Suite, trial: int, path: Path) -> Trial:
    """Film one trial at real speed, 25 pictures a second."""
    import imageio.v2 as imageio

    sim = Simulation(robot, brain)
    camera, count = Camera(sim), 0
    with imageio.get_writer(path, fps=25, quality=7, macro_block_size=2) as video:

        def film(sim: Simulation) -> None:
            nonlocal count
            if count % 2 == 0:
                video.append_data(camera.picture(sim))
            count += 1

        result = run_trial(sim, suite, trial, on_step=film)
    camera.close()
    return result
