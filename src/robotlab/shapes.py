"""Reading and writing the 3D shapes that come with robots: STL and COLLADA files."""

import re
import struct
import xml.etree.ElementTree as ET
from collections.abc import Iterator

import numpy as np

_STL = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")])
GREY = (0.7, 0.72, 0.75, 1.0)
Coloured = tuple[tuple[float, ...], np.ndarray]  # a colour, and triangles shaped [n, 3, 3]


def read_stl(data: bytes) -> np.ndarray:
    """Triangles shaped [n, 3, 3], from either kind of STL file."""
    if len(data) >= 84:
        (count,) = struct.unpack_from("<I", data, 80)
        if len(data) >= 84 + 50 * count > 84:
            return np.frombuffer(data, _STL, count, 84)["corners"].astype(np.float64)
    numbers = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)
    if not numbers or len(numbers) % 3:
        raise ValueError("it isn't a complete STL file")
    return np.array(numbers, dtype="S32").astype(np.float64).reshape(-1, 3, 3)


def write_stl(triangles: np.ndarray) -> bytes:
    rows = np.zeros(len(triangles), _STL)
    rows["corners"] = triangles
    return b"\0" * 80 + struct.pack("<I", len(rows)) + rows.tobytes()


def lighter(triangles: np.ndarray, most: int) -> np.ndarray:
    """The same shape with at most this many triangles. Points that are close together become one."""
    if len(triangles) <= most:
        return triangles
    points = triangles.reshape(-1, 3)
    low, size = points.min(axis=0), float(np.ptp(points, axis=0).max()) or 1.0

    def merged(cells: int) -> np.ndarray:
        spots = np.floor((points - low) / size * cells + 0.5).astype(np.int64)
        keys = spots @ np.array([1, cells + 2, (cells + 2) ** 2])
        _, which, counts = np.unique(keys, return_inverse=True, return_counts=True)
        middle = np.stack([np.bincount(which, points[:, i]) / counts for i in range(3)], axis=1)
        faces = which.reshape(-1, 3)
        a, b, c = faces.T
        faces = faces[(a != b) & (b != c) & (a != c)]
        _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        return middle[faces[np.sort(first)]]

    low_cells, high_cells = 4, 512
    while high_cells - low_cells > 1:
        cells = (low_cells + high_cells) // 2
        if len(merged(cells)) <= most:
            low_cells = cells
        else:
            high_cells = cells
    return merged(low_cells)


# COLLADA. Only the shapes and their plain colours.


def read_dae(data: bytes) -> list[Coloured]:
    root = ET.fromstring(data)
    for e in root.iter():
        e.tag = e.tag.rpartition("}")[2]
    unit = root.find("asset/unit")
    metres = float(unit.get("meter", 1)) if unit is not None else 1.0
    by_id = {e.get("id"): e for e in root.iter() if e.get("id")}
    colours = {
        i: _colour(by_id, e) for i, e in by_id.items() if e is not None and e.tag == "material"
    }
    found: dict[tuple[float, ...], list[np.ndarray]] = {}
    scene = root.find("library_visual_scenes/visual_scene")
    nodes = [] if scene is None else scene.findall("node")
    for node in nodes:
        for colour, triangles in _node(node, np.eye(4), by_id, colours, 0):
            found.setdefault(colour, []).append(triangles)
    if not nodes:
        for geometry in root.iter("geometry"):
            for _, triangles in _geometry(geometry):
                found.setdefault(GREY, []).append(triangles)
    if not found:
        raise ValueError("there is no shape in it")
    return [(colour, np.concatenate(parts) * metres) for colour, parts in found.items()]


def _colour(by_id: dict, material: ET.Element) -> tuple[float, ...]:
    effect = material.find("instance_effect")
    effect = by_id.get(effect.get("url", "")[1:]) if effect is not None else None
    colour = effect.find(".//diffuse/color") if effect is not None else None
    if colour is None or not colour.text:
        return GREY
    numbers = [min(1.0, max(0.0, float(x))) for x in colour.text.split()[:3]]
    return (*numbers, 1.0) if len(numbers) == 3 else GREY


def _node(node, place: np.ndarray, by_id: dict, colours: dict, depth: int) -> Iterator[Coloured]:
    if depth > 50:
        raise ValueError("its parts are nested too deeply")
    for e in node:
        numbers = [float(x) for x in (e.text or "").split()] if len(e) == 0 else []
        if e.tag == "matrix":
            place = place @ np.array(numbers).reshape(4, 4)
        elif e.tag in ("translate", "scale", "rotate"):
            step = np.eye(4)
            if e.tag == "translate":
                step[:3, 3] = numbers
            elif e.tag == "scale":
                step[:3, :3] = np.diag(numbers)
            else:
                step[:3, :3] = _turn(np.array(numbers[:3]), np.radians(numbers[3]))
            place = place @ step
    for use in node.findall("instance_geometry"):
        geometry = by_id.get(use.get("url", "")[1:])
        named = {
            m.get("symbol"): colours.get(m.get("target", "")[1:], GREY)
            for m in use.iter("instance_material")
        }
        for symbol, triangles in _geometry(geometry) if geometry is not None else ():
            yield named.get(symbol, GREY), triangles @ place[:3, :3].T + place[:3, 3]
    for use in node.findall("instance_node"):
        other = by_id.get(use.get("url", "")[1:])
        if other is not None:
            yield from _node(other, place, by_id, colours, depth + 1)
    for child in node.findall("node"):
        yield from _node(child, place, by_id, colours, depth + 1)


def _turn(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis / (np.linalg.norm(axis) or 1)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def _geometry(geometry: ET.Element) -> Iterator[tuple[str | None, np.ndarray]]:
    mesh = geometry.find("mesh")
    if mesh is None:
        return
    points = {}
    for source in mesh.findall("source"):
        numbers = source.find("float_array")
        if numbers is not None and numbers.text:
            accessor = source.find("technique_common/accessor")
            stride = int(accessor.get("stride", 3)) if accessor is not None else 3
            flat = np.array(numbers.text.split(), dtype=np.float64)
            points[source.get("id")] = flat[: len(flat) // stride * stride].reshape(-1, stride)
    corners = {
        v.get("id"): i.get("source", "")[1:]
        for v in mesh.findall("vertices")
        for i in v.findall("input")
        if i.get("semantic") == "POSITION"
    }
    for shape in mesh:
        if shape.tag not in ("triangles", "polylist", "polygons"):
            continue
        inputs = shape.findall("input")
        vertex = next(i for i in inputs if i.get("semantic") == "VERTEX")
        width = 1 + max(int(i.get("offset", 0)) for i in inputs)
        rows = [np.array((p.text or "").split(), dtype=np.int64) for p in shape.findall("p")]
        if not rows:
            continue
        counts = [len(r) // width for r in rows]
        index = np.concatenate(rows).reshape(-1, width)[:, int(vertex.get("offset", 0))]
        if shape.tag == "triangles":
            faces = index[: len(index) // 3 * 3].reshape(-1, 3)
        else:
            if shape.tag == "polylist":
                counts = [int(n) for n in (shape.findtext("vcount") or "").split()]
            starts = np.cumsum([0, *counts])
            faces = np.array(
                [
                    (index[s], index[s + i], index[s + i + 1])
                    for s, n in zip(starts, counts, strict=False)
                    for i in range(1, n - 1)
                ]
            )
        if len(faces):
            yield (
                shape.get("material"),
                points[corners[vertex.get("source", "")[1:]]][faces][..., :3],
            )
