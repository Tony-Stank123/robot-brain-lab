"""Turn a simulation into what a 3D viewer needs: shapes once, then positions many times a second."""

import struct

import mujoco
import numpy as np

from .robots.base import PREFIX
from .simulation import SOLID_GROUPS, Simulation

VISIBLE_GROUPS = (0, 1, 2)  # MuJoCo's own convention: groups 3 and up are for collisions only
_HEADER = struct.Struct("<IId")  # frame number, scene version, simulated time
_SHAPES = {
    mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
    mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule",
    mujoco.mjtGeom.mjGEOM_ELLIPSOID: "ellipsoid",
    mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
    mujoco.mjtGeom.mjGEOM_BOX: "box",
    mujoco.mjtGeom.mjGEOM_MESH: "mesh",
}


def shown_bodies(sim: Simulation) -> list[int]:
    """The machine's bodies, main body first, then the objects around it."""
    model = sim.model
    names = [model.body(b).name for b in range(model.nbody)]
    machine = [b for b, n in enumerate(names) if n.startswith(PREFIX)]
    return machine + [b for b, n in enumerate(names) if n.startswith("object")]


def lane_gap(sim: Simulation) -> float:
    """How far apart two machines are drawn in the Arena, in metres."""
    return 3.0 if sim.world.objects else 1.2


def _extent(sim: Simulation) -> tuple[float, float]:
    """How far the machine reaches to its sides, and how tall it is, in metres."""
    model, data, robot = sim.model, mujoco.MjData(sim.model), sim.robot
    data.qpos[:7] = 0, 0, robot.standing_height, 1, 0, 0, 0
    if robot.kind != "wheels":
        data.qpos[sim._qpos] = robot.standing_pose
    mujoco.mj_kinematics(model, data)
    corners = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
    points = [np.zeros((1, 3))]
    for g in range(model.ngeom):
        if model.geom_group[g] in VISIBLE_GROUPS and _is_machine(model, model.geom_bodyid[g]):
            box = model.geom_aabb[g, :3] + corners * model.geom_aabb[g, 3:]
            points.append(box @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
    points = np.concatenate(points)
    return float(np.linalg.norm(points[:, :2], axis=1).max()), float(points[:, 2].max())


def _is_machine(model: mujoco.MjModel, body: int) -> bool:
    return model.body(body).name.startswith(PREFIX)


def scene_description(sim: Simulation, version: int = 1, lanes: int = 1) -> dict:
    model, robot = sim.model, sim.robot
    bodies, (reach, tall) = shown_bodies(sim), _extent(sim)
    names = [model.body(b).name.removeprefix(PREFIX) for b in bodies]
    parts = []
    # Details called look_ are sites: they are seen, but have no weight and touch nothing
    looks = [s for s in range(model.nsite) if "look_" in model.site(s).name]
    for g in range(model.ngeom):
        shape = _SHAPES.get(model.geom_type[g])
        body = int(model.geom_bodyid[g])
        if model.geom_group[g] not in VISIBLE_GROUPS or shape is None or body not in bodies:
            continue
        index = bodies.index(body)
        mine = names[index].startswith("object")
        parts.append(
            {
                "body": index,
                "kind": sim.world.objects[int(names[index][6:])].kind
                if mine
                else names[index].split("_")[-1],
                "object": mine,
                "movable": mine and sim.world.objects[int(names[index][6:])].movable,
                "shape": shape,
                "mesh": int(model.geom_dataid[g]),
                "size": model.geom_size[g].tolist(),
                "colour": model.geom_rgba[g][:3].tolist(),
                "alpha": float(model.geom_rgba[g][3]),
                "pos": model.geom_pos[g].tolist(),
                "quat": model.geom_quat[g].tolist(),  # w, x, y, z
            }
        )
    for s in looks:
        body = bodies.index(int(model.site_bodyid[s]))
        parts.append(
            {
                "body": body,
                "kind": names[body].split("_")[-1],
                "object": False,
                "movable": False,
                "shape": _SHAPES[model.site_type[s]],
                "mesh": -1,
                "size": model.site_size[s].tolist(),
                "colour": model.site_rgba[s][:3].tolist(),
                "alpha": float(model.site_rgba[s][3]),
                "pos": model.site_pos[s].tolist(),
                "quat": model.site_quat[s].tolist(),
            }
        )
    return {
        "version": version,
        "lanes": lanes,
        "lane_gap": lane_gap(sim),
        "robot": {
            "id": robot.id,
            "name": robot.name,
            "kind": robot.kind,
            "licence": robot.licence,
            "citation": robot.citation,
            "height": robot.standing_height,
            "reach": reach,
            "tall": tall,
        },
        "bodies": names,
        "feet": list(robot.foot_names),
        "parts": parts,
        "flag": _flag(sim),
    }


def _flag(sim: Simulation) -> list[float] | None:
    """Where the foot of the flag is: x, y and height. It stands on whatever is there."""
    if sim.world.flag is None:
        return None
    x, y = sim.world.flag
    top, geom = np.array([x, y, 20.0]), np.zeros(1, np.int32)
    mujoco.mj_kinematics(sim.model, sim.data)
    far = mujoco.mj_ray(sim.model, sim.data, top, np.array([0, 0, -1.0]), SOLID_GROUPS, 1, -1, geom)
    return [x, y, max(0.0, 20.0 - far)]


def mesh_bytes(model: mujoco.MjModel, mesh: int) -> bytes:
    """Triangles as little-endian float32: x, y, z, then the normal, for each corner."""
    if not 0 <= mesh < model.nmesh:
        raise IndexError(mesh)

    def block(start, count):
        return slice(start[mesh], start[mesh] + count[mesh])

    faces = block(model.mesh_faceadr, model.mesh_facenum)
    verts = model.mesh_vert[block(model.mesh_vertadr, model.mesh_vertnum)]
    normals = model.mesh_normal[block(model.mesh_normaladr, model.mesh_normalnum)]
    corners = verts[model.mesh_face[faces]].reshape(-1, 3)
    corner_normals = normals[model.mesh_facenormal[faces]].reshape(-1, 3)
    return np.hstack([corners, corner_normals]).astype("<f4").tobytes()


def pack_frame(seq: int, version: int, sims: list[Simulation]) -> bytes:
    """Positions of every body, one machine after the other. Each one gets its own lane."""
    lanes = []
    for lane, sim in enumerate(sims):
        bodies = shown_bodies(sim)
        poses = np.hstack([sim.data.xpos[bodies], sim.data.xquat[bodies]])
        poses[:, 1] -= lane * lane_gap(sim)
        lanes.append(poses)
    return _HEADER.pack(seq, version, sims[0].data.time) + np.vstack(lanes).astype("<f4").tobytes()


def unpack_frame(frame: bytes) -> dict:
    seq, version, time = _HEADER.unpack_from(frame)
    return {
        "seq": seq,
        "version": version,
        "time": time,
        "poses": np.frombuffer(frame, "<f4", offset=_HEADER.size).reshape(-1, 7),
    }
