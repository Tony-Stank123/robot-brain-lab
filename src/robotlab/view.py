"""Turn a simulation into what a 3D viewer needs: shapes once, then body positions many times a second."""

import struct

import mujoco
import numpy as np

from .robots.base import PREFIX
from .simulation import Simulation

VISUAL_GROUP = 2
_HEADER = struct.Struct("<IId")  # frame number, unused, simulated time


def _robot_bodies(model: mujoco.MjModel) -> list[int]:
    return [b for b in range(model.nbody) if model.body(b).name.startswith(PREFIX)]


def scene_description(sim: Simulation) -> dict:
    model, robot = sim.model, sim.robot
    bodies = _robot_bodies(model)
    names = [model.body(b).name.removeprefix(PREFIX) for b in bodies]
    parts = []
    for g in range(model.ngeom):
        if model.geom_group[g] != VISUAL_GROUP or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        body = bodies.index(int(model.geom_bodyid[g]))
        parts.append(
            {
                "body": body,
                "kind": names[body].split("_")[-1],
                "mesh": int(model.geom_dataid[g]),
                "pos": model.geom_pos[g].tolist(),
                "quat": model.geom_quat[g].tolist(),  # w, x, y, z
            }
        )
    return {
        "robot": {
            "id": robot.id,
            "name": robot.name,
            "licence": robot.licence,
            "citation": robot.citation,
        },
        "bodies": names,
        "feet": list(robot.feet),
        "parts": parts,
    }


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


def pack_frame(seq: int, sim: Simulation) -> bytes:
    bodies = _robot_bodies(sim.model)
    poses = np.hstack([sim.data.xpos[bodies], sim.data.xquat[bodies]]).astype("<f4")
    return _HEADER.pack(seq, 0, sim.data.time) + poses.tobytes()


def unpack_frame(frame: bytes) -> dict:
    seq, _, time = _HEADER.unpack_from(frame)
    return {
        "seq": seq,
        "time": time,
        "poses": np.frombuffer(frame, "<f4", offset=_HEADER.size).reshape(-1, 7),
    }
