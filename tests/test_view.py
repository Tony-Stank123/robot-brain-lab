import numpy as np
import pytest

from robotlab.brains import StandBrain
from robotlab.simulation import Simulation
from robotlab.view import mesh_bytes, pack_frame, scene_description, unpack_frame


@pytest.fixture(scope="module")
def sim():
    return Simulation("unitree_go1", StandBrain(12))


def test_scene_lists_only_visible_robot_parts(sim):
    scene = scene_description(sim)
    assert len(scene["parts"]) == 13  # trunk + 4 x (hip, thigh, calf)
    assert {p["kind"] for p in scene["parts"]} == {"trunk", "hip", "thigh", "calf"}
    assert scene["bodies"][0] == "trunk"


def test_mesh_is_triangles_with_unit_normals(sim):
    mesh = scene_description(sim)["parts"][0]["mesh"]
    data = np.frombuffer(mesh_bytes(sim.model, mesh), "<f4").reshape(-1, 6)
    assert len(data) % 3 == 0 and len(data) > 300
    np.testing.assert_allclose(np.linalg.norm(data[:, 3:], axis=1), 1, atol=1e-3)


def test_parts_put_feet_on_the_floor(sim):
    """Rebuild world positions as the browser does. The lowest point must touch the ground."""
    import mujoco

    scene, d = scene_description(sim), sim.data
    lowest = np.inf
    for part in scene["parts"]:
        verts = np.frombuffer(mesh_bytes(sim.model, part["mesh"]), "<f4").reshape(-1, 6)[:, :3]
        body = sim.model.body("robot/" + scene["bodies"][part["body"]]).id
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, np.array(part["quat"], dtype=float))
        local = verts @ r.reshape(3, 3).T + part["pos"]
        lowest = min(lowest, (local @ d.xmat[body].reshape(3, 3).T + d.xpos[body])[:, 2].min())
    assert -0.02 < lowest < 0.02


def test_frame_round_trip(sim):
    frame = unpack_frame(pack_frame(7, sim))
    assert frame["seq"] == 7
    assert frame["time"] == pytest.approx(sim.data.time)
    np.testing.assert_allclose(frame["poses"][0, :3], sim.data.body("robot/trunk").xpos, atol=1e-6)
