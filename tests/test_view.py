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
    frame = unpack_frame(pack_frame(7, 3, [sim]))
    assert frame["seq"] == 7 and frame["version"] == 3
    assert frame["time"] == pytest.approx(sim.data.time)
    np.testing.assert_allclose(frame["poses"][0, :3], sim.data.body("robot/trunk").xpos, atol=1e-6)


def test_objects_and_simple_shapes_are_described():
    from robotlab.brains import RestBrain
    from robotlab.worlds import Object, World

    rover = Simulation("rover", RestBrain(4), World((Object("ball", 1, 0, movable=True),)))
    scene = scene_description(rover)
    ball = next(p for p in scene["parts"] if p["object"])
    assert ball["shape"] == "sphere" and ball["kind"] == "ball"
    assert {p["shape"] for p in scene["parts"] if not p["object"]} == {"box", "cylinder"}
    assert len(unpack_frame(pack_frame(1, 1, [rover]))["poses"]) == len(scene["bodies"])


def test_a_rival_gets_its_own_lane(sim):
    poses = unpack_frame(pack_frame(1, 1, [sim, sim]))["poses"]
    half = len(poses) // 2
    np.testing.assert_allclose(poses[0, 1] - poses[half, 1], 1.2, atol=1e-5)


@pytest.mark.parametrize(
    ("robot", "physics"), [("rover", "cc481c331110409f"), ("drone", "e6b8685f2e6a5e49")]
)
def test_details_for_the_eye_change_no_physics(robot, physics):
    """Hubs, lenses and feet make a machine readable. A brain must not notice them."""
    from robotlab.brains import RestBrain
    from robotlab.physics import physics_hash
    from robotlab.robots import load_robot

    sim = Simulation(robot, RestBrain(4))
    parts = scene_description(sim)["parts"]
    drawn = sum(sim.model.geom_group[g] in (1, 2) for g in range(sim.model.ngeom))
    assert len(parts) > drawn
    assert all(0 < p["alpha"] <= 1 for p in parts)
    assert physics_hash(load_robot(robot).build_model()) == physics


def test_the_flag_stands_on_whatever_is_there():
    from robotlab.brains import StandBrain
    from robotlab.worlds import Object, World

    box = Object("box", 3.0, 0.0, (1.0, 1.0, 0.1))
    for world, wanted in (
        (World(), None),
        (World(flag=(3.0, 0.0)), [3.0, 0.0, 0.0]),
        (World((box,), flag=(3.0, 0.0)), [3.0, 0.0, 0.1]),
    ):
        flag = scene_description(Simulation("unitree_go1", StandBrain(12), world))["flag"]
        assert flag == (wanted and pytest.approx(wanted, abs=0.01))


def test_the_view_knows_how_big_a_machine_is(sim):
    """So that the camera stands far enough from a tall one."""
    robot = scene_description(sim)["robot"]
    assert 0.35 < robot["tall"] < 0.5 and 0.3 < robot["reach"] < 0.55
    from robotlab.brains import RestBrain

    rover = scene_description(Simulation("rover", RestBrain(4)))["robot"]
    assert 0.05 < rover["tall"] < 0.4 and 0.15 < rover["reach"] < 0.4
