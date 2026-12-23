"""Brings in machines made for other programs: URDF files, MuJoCo files, and the shapes with them.

MuJoCo reads what came, and a clean new model is written from the result. So it makes no difference
which program a machine was made for. No code is run from it, and it can't read other files.
"""

import io
import itertools
import json
import math
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any

import mujoco
import numpy as np

from .robots import MachineError, load_folder
from .shapes import GREY, lighter, read_dae, read_stl, write_stl

MOST_BYTES = 400_000_000  # unpacked
MOST_FILES = 5_000
MOST_MOTORS = 64
_MODELS = {".urdf", ".xml", ".mjcf"}
_SHAPES = {".stl", ".obj", ".msh", ".dae"}
_KEPT = _MODELS | _SHAPES | {".png", ".hf"}
_WHY_NOT = {
    ".xacro": "This is a xacro file, a template that ROS turns into a URDF. On a computer with ROS, "
    "run: xacro robot.urdf.xacro > robot.urdf. Then bring in the URDF.",
    ".sdf": "This is an SDF file, made for Gazebo. The app reads URDF and MuJoCo files. "
    "Many robots that have an SDF also have a URDF.",
    ".usd": "This is a USD file. The app reads URDF and MuJoCo files.",
    ".step": "This is a drawing of parts. It doesn't say where the joints are. Most CAD programs "
    "have an add-on that exports a URDF, which does.",
}
_WHY_NOT |= dict.fromkeys((".usda", ".usdc", ".usdz"), _WHY_NOT[".usd"])
_WHY_NOT |= dict.fromkeys(
    (".stp", ".iges", ".igs", ".f3d", ".sldprt", ".sldasm", ".fbx", ".blend", ".gltf", ".glb"),
    _WHY_NOT[".step"],
)
_NEEDS = "Bring in a URDF or a MuJoCo file, together with the shapes that belong to it."

HINGE, SLIDE = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)
BALL, FREE = int(mujoco.mjtJoint.mjJNT_BALL), int(mujoco.mjtJoint.mjJNT_FREE)
MESH = int(mujoco.mjtGeom.mjGEOM_MESH)
_SOLID, _SEEN = 3, 1  # the groups for what touches things, and for what you see
_FAST = 62.8  # how quickly a held joint reacts, in rad/s. The same as for the dogs in mjlab
_NOT_DRIVEN = re.compile(r"caster|castor|passive|idler|free_?wheel", re.IGNORECASE)
_ROTOR = re.compile(r"prop|rotor|blade", re.IGNORECASE)


class ImportProblem(ValueError):
    """It can't be brought in. The message is safe to show to a beginner."""


# Taking in the files


def unpack(files: Mapping[str, bytes]) -> dict[str, bytes]:
    """Open any zip files, and keep only what can belong to a machine, under safe names."""
    out: dict[str, bytes] = {}
    room = MOST_BYTES

    def keep(name: str, data: bytes) -> None:
        nonlocal room
        room -= len(data)
        if room < 0 or len(out) >= MOST_FILES:
            raise ImportProblem("This is too big. Leave out what doesn't belong to the machine.")
        out[name] = data

    for name, data in files.items():
        if not name.lower().endswith(".zip"):
            keep(_safe(name), data)
            continue
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for entry in z.infolist():
                    if entry.is_dir() or not _wanted(entry.filename):
                        continue
                    with z.open(entry) as f:  # what the zip says about its size may be a lie
                        keep(_safe(entry.filename), f.read(room + 1))
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError) as e:
            raise ImportProblem(f"The zip file can't be opened: {e}") from None
    return {n: d for n, d in out.items() if _wanted(n)}


def _wanted(name: str) -> bool:
    path = PurePosixPath(name.replace("\\", "/"))
    if "__MACOSX" in path.parts:
        return False
    return path.suffix.lower() in _KEPT | set(_WHY_NOT) or _is_licence(name)


def _is_licence(name: str) -> bool:
    return PurePosixPath(name).stem.lower() in ("license", "licence", "copying")


def _safe(name: str) -> str:
    parts = [p for p in re.split(r"[\\/]+", name) if p not in ("", ".", "..") and ":" not in p]
    return "/".join(parts) or "file"


def _find(files: Mapping[str, bytes], wanted: str, near: str = "") -> str | None:
    """The file that a model means. The folders in front of it often differ, so the best match wins."""
    ends = [p.lower() for p in re.split(r"[\\/]+", wanted) if p not in ("", ".", "..")]
    if not ends:
        return None

    def score(name: str) -> tuple[int, int]:
        parts = name.lower().split("/")
        same = 0
        while same < min(len(parts), len(ends)) and parts[-1 - same] == ends[-1 - same]:
            same += 1
        home = near.lower().split("/")[:-1]
        shared = sum(1 for a, b in zip(parts, home, strict=False) if a == b)
        return same, shared

    best = max(files, key=score, default=None)
    return best if best and score(best)[0] else None


# Reading the model


@dataclass
class _Source:
    """A model as it came, ready for MuJoCo, with what its file says beyond that."""

    spec: mujoco.MjSpec
    title: str = ""
    urdf: bool = False
    bolted: bool = False
    driven: set[str] = field(default_factory=set)  # joints that the file calls driven
    follows: list[tuple[str, str, float, float]] = field(default_factory=list)
    simplified: bool = False
    rotors: list[tuple[str, np.ndarray]] = field(default_factory=list)  # and where they are


def _parse(name: str, data: bytes) -> ET.Element:
    try:
        root = ET.fromstring(data)
    except ET.ParseError as e:
        raise ImportProblem(f"{name} can't be read. It isn't complete XML: {e}") from None
    return root


def _candidates(files: Mapping[str, bytes]) -> list[str]:
    """The files that describe a machine, the likeliest one first."""
    found, included = {}, set()
    broken: ImportProblem | None = None
    for name, data in files.items():
        if PurePosixPath(name).suffix.lower() not in _MODELS:
            continue
        try:
            root = _parse(name, data)
        except ImportProblem as e:
            broken = e
            continue
        if root.tag == "robot" and root.find("link") is not None:
            found[name] = (0, sum(1 for _ in root.iter("joint")))
        elif root.tag == "mujoco":
            uses = [i.get("file", "") for i in root.iter("include")]
            included |= {_find(files, u, name) for u in uses}
            joints = sum(1 for tag in ("joint", "freejoint") for _ in root.iter(tag))
            # A file that only places a robot in a scene comes last
            found[name] = (0 if joints else 2, joints)
    if not found:
        if broken:
            raise broken
        for name in files:
            if why := _WHY_NOT.get(PurePosixPath(name).suffix.lower()):
                raise ImportProblem(why)
        raise ImportProblem(f"There is no machine in this. {_NEEDS}")
    return sorted(
        found, key=lambda n: (found[n][0], n in included and found[n][1] == 0, -found[n][1], len(n))
    )


class _Assets(dict):
    """The shapes a model uses, each under a new, simple name."""

    def __init__(self, files: Mapping[str, bytes], home: str):
        super().__init__()
        self.files, self.home, self.missing, self.simplified = files, home, [], False
        self.known: dict[str, str] = {}

    def shape(self, wanted: str) -> str:
        """The new name of a shape file, or "" if it didn't come along."""
        name = _find(self.files, wanted, self.home)
        if name is None:
            self.missing.append(PurePosixPath(wanted.replace("\\", "/")).name)
            return ""
        if name not in self.known:
            data, suffix = self.files[name], PurePosixPath(name).suffix.lower()
            if suffix == ".stl":
                data = self.stl(name, _read(name, read_stl, data))
            self.known[name] = f"f{len(self)}{suffix}"
            self[self.known[name]] = data
        return self.known[name]

    def stl(self, name: str, triangles: np.ndarray) -> bytes:
        if not np.isfinite(triangles).all():
            raise ImportProblem(f"{name} has numbers in it that make no sense.")
        less = lighter(triangles, 100_000)  # MuJoCo takes 200,000 at most
        self.simplified |= len(less) < len(triangles)
        return write_stl(less)

    def dae(self, wanted: str) -> list[tuple[tuple[float, ...], str]]:
        """A COLLADA file as one STL for each colour."""
        name = _find(self.files, wanted, self.home)
        if name is None:
            self.missing.append(PurePosixPath(wanted.replace("\\", "/")).name)
            return []
        if name not in self.known:
            parts = _read(name, read_dae, self.files[name])
            colours = []
            for colour, triangles in parts:
                new = f"f{len(self)}.stl"
                self[new] = self.stl(name, triangles)
                colours.append((colour, new))
            self.known[name] = json.dumps(colours)
        return [(tuple(c), n) for c, n in json.loads(self.known[name])]

    def check(self) -> None:
        if self.missing:
            names = list(dict.fromkeys(self.missing))
            more = f" and {len(names) - 6} more" if len(names) > 6 else ""
            raise ImportProblem(
                f"Some files are missing: {', '.join(names[:6])}{more}. "
                "Choose the whole folder, or a zip of it."
            )


def _read(name: str, reader, data: bytes):
    try:
        return reader(data)
    except (ValueError, KeyError, StopIteration, IndexError, TypeError, ET.ParseError) as e:
        raise ImportProblem(f"The shape {name} can't be read: {e or 'it is incomplete'}.") from None


def _read_urdf(root: ET.Element, assets: _Assets) -> _Source:
    if any("xacro" in e.tag for e in root.iter()):
        raise ImportProblem(_WHY_NOT[".xacro"])
    source = _Source(mujoco.MjSpec(), root.get("name", ""), urdf=True)
    _drop_empty_roots(root, source)
    for e in root.iter():
        for texture in e.findall("texture"):
            e.remove(texture)
    for link in root.findall("link"):
        for kind in ("visual", "collision"):
            for part in link.findall(kind):
                mesh = part.find("geometry/mesh")
                if mesh is None:
                    continue
                wanted = re.sub(r"^\w+://", "", mesh.get("filename", ""))
                if not wanted.lower().endswith(".dae"):
                    mesh.set("filename", assets.shape(wanted))
                    continue
                link.remove(part)
                for colour, new in assets.dae(wanted):
                    copy = ET.fromstring(ET.tostring(part))
                    copy.find("geometry/mesh").set("filename", new)
                    if kind == "visual" and (colour != GREY or copy.find("material") is None):
                        for old in copy.findall("material"):
                            copy.remove(old)
                        material = ET.SubElement(copy, "material", name=f"c{colour}")
                        ET.SubElement(material, "color", rgba=" ".join(map(str, colour)))
                    link.append(copy)
    for joint in root.findall("joint"):
        name = joint.get("name", "")
        if joint.get("type") in ("floating", "planar"):
            raise ImportProblem(
                f"The joint {name} moves in more than one way, which isn't supported."
            )
        mimic = joint.find("mimic")
        if mimic is not None:
            factor, start = float(mimic.get("multiplier", 1)), float(mimic.get("offset", 0))
            source.follows.append((name, mimic.get("joint", ""), factor, start))
            joint.remove(mimic)
    for drive in root.findall("transmission"):
        source.driven |= {j.get("name", "") for j in drive.findall("joint")}
    assets.check()
    for old in root.findall("mujoco"):
        root.remove(old)
    ET.SubElement(ET.SubElement(root, "mujoco"), "compiler", discardvisual="false", strippath="false", fusestatic="false")  # fmt: skip
    source.spec = _spec(root, assets)
    return source


def _drop_empty_roots(root: ET.Element, source: _Source) -> None:
    """Many files begin with a link that has no weight or shape, on the floor or to bolt it to the world."""
    while True:
        joints = root.findall("joint")
        children = {j.find("child").get("link") for j in joints if j.find("child") is not None}
        tops = [e for e in root.findall("link") if e.get("name") not in children]
        if len(tops) != 1 or any(tops[0].find(t) is not None for t in ("visual", "collision", "inertial")):  # fmt: skip
            return
        mine = [
            j
            for j in joints
            if j.find("parent") is not None and j.find("parent").get("link") == tops[0].get("name")
        ]
        if len(mine) != 1 or mine[0].get("type") not in ("fixed", "floating"):
            return
        if tops[0].get("name") == "world" and mine[0].get("type") == "fixed":
            source.bolted = True
        root.remove(tops[0])
        root.remove(mine[0])


def _read_mjcf(root: ET.Element, assets: _Assets) -> _Source:
    def fill_in(parent: ET.Element, depth: int) -> None:
        for i, child in reversed(list(enumerate(parent))):
            if child.tag != "include":
                fill_in(child, depth)
                continue
            name = _find(assets.files, child.get("file", ""), assets.home)
            parent.remove(child)
            if name is None or depth > 20:
                assets.missing.append(child.get("file", "a file"))
                continue
            other = _parse(name, assets.files[name])
            fill_in(other, depth + 1)
            for piece in reversed(list(other)):
                parent.insert(i, piece)

    fill_in(root, 0)
    source = _Source(mujoco.MjSpec(), root.get("model", ""))
    for compiler in root.iter("compiler"):
        for key in ("meshdir", "texturedir", "assetdir", "strippath"):
            compiler.attrib.pop(key, None)
    # Pictures on the outside aren't shown, only plain colours
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag in ("texture", "skin", "layer") or (parent.tag == "mujoco" and child.tag in ("keyframe",) and not len(child)):  # fmt: skip
                parent.remove(child)
        parent.attrib.pop("texture", None) if parent.tag == "material" else None
    for e in root.iter():
        for key in [k for k in e.attrib if k.startswith("file")]:
            wanted = e.get(key, "")
            if e.tag == "mesh" and not e.get("name"):
                e.set("name", PurePosixPath(wanted.replace("\\", "/")).stem)
            if e.tag not in ("mesh", "hfield"):
                raise ImportProblem(f"It uses a <{e.tag}> file, which isn't supported.")
            e.set(key, assets.shape(wanted))
    assets.check()
    source.spec = _spec(root, assets)
    return source


def _spec(root: ET.Element, assets: _Assets) -> mujoco.MjSpec:
    try:
        spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"), assets=dict(assets))
    except (ValueError, TypeError) as e:
        raise ImportProblem(f"MuJoCo can't read it: {_plain(e)}") from None
    spec.compiler.balanceinertia = True
    spec.compiler.boundmass = max(spec.compiler.boundmass, 1e-4)
    spec.compiler.boundinertia = max(spec.compiler.boundinertia, 1e-8)
    return spec


def _plain(error: Exception) -> str:
    return " ".join(str(error).split())[:300].removeprefix("Error: ").rstrip(".") + "."


def _compile(spec: mujoco.MjSpec) -> mujoco.MjModel:
    try:
        return spec.compile()
    except ValueError as e:
        raise ImportProblem(f"MuJoCo can't build it: {_plain(e)}") from None


def _loosen(source: _Source) -> tuple[mujoco.MjModel, int]:
    """The whole model with every fixed part joined to what carries it, and the body of the machine."""
    spec = source.spec
    first = _compile(spec)
    # Each body right under the world, with how many joints it carries
    joints = np.zeros(first.nbody, int)
    for j in range(first.njnt):
        joints[first.body_rootid[first.jnt_bodyid[j]]] += 1
    weight = first.body_subtreemass
    tops = [b for b in range(1, first.nbody) if first.body_parentid[b] == 0]
    if not tops:
        raise ImportProblem(f"There is no machine in this. {_NEEDS}")
    top = max(tops, key=lambda b: (joints[b], weight[b]))
    own = [j for j in range(first.njnt) if first.jnt_bodyid[j] == top]
    kinds = [int(first.jnt_type[j]) for j in own]
    trunk = next(b for b in spec.bodies if b.id == top)
    if not trunk.name:
        trunk.name = "robotlab_trunk"
    if kinds != [FREE]:
        if not own and not source.urdf:
            source.bolted = True
        for joint in list(trunk.joints):
            spec.delete(joint)
        trunk.add_freejoint(name="robotlab_free")
        while spec.keys:
            spec.delete(spec.keys[0])
    if source.urdf and _is_arm(first, top):
        source.bolted = True
    if sum(1 for b in spec.bodies if _ROTOR.search(b.name)) >= 3:
        # Their names are gone once they are joined to the body
        loose = _compile(spec)
        d, body = mujoco.MjData(loose), loose.body(trunk.name).id
        mujoco.mj_kinematics(loose, d)
        source.rotors = [
            (loose.body(b).name, _seen_from(d, body, d.xpos[b]) + d.xpos[body])
            for b in range(1, loose.nbody)
            if b != body and _ROTOR.search(loose.body(b).name)
        ]
    spec.compiler.fusestatic = True
    model = _compile(spec)
    return model, model.body(trunk.name).id


def _seen_from(d: mujoco.MjData, body: int, place: np.ndarray) -> np.ndarray:
    return d.xmat[body].reshape(3, 3).T @ (place - d.xpos[body])


def _is_arm(m: mujoco.MjModel, top: int) -> bool:
    """One long chain from a base: a robot arm, which stands bolted to something."""
    jointed = [b for b in range(1, m.nbody) if m.body_jntnum[b] and b != top]
    first = [b for b in jointed if not any(p in jointed for p in _ancestors(m, b))]
    unlimited = [j for j in range(m.njnt) if m.jnt_type[j] == HINGE and not m.jnt_limited[j]]
    return len(first) == 1 and len(jointed) >= 4 and len(unlimited) < 2


def _ancestors(m: mujoco.MjModel, body: int) -> list[int]:
    out = []
    while body := int(m.body_parentid[body]):
        out.append(body)
    return out


# Writing a clean model


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]


class _Clean:
    """The new model: only bodies, joints, shapes and links, with simple names, each used once."""

    def __init__(self, m: mujoco.MjModel, trunk: int, source: _Source, front: int):
        self.m, self.source = m, source
        self.spec = mujoco.MjSpec()
        self.spec.compiler.degree = False
        self.spec.compiler.balanceinertia = True
        self.spec.meshdir = "shapes"
        self.taken: set[str] = set()
        self.bodies = [b for b in range(1, m.nbody) if b == trunk or trunk in _ancestors(m, b)]
        inside = set(self.bodies)
        self.joints = [
            j for j in range(m.njnt) if m.jnt_bodyid[j] in inside and m.jnt_bodyid[j] != trunk
        ]
        if balls := [j for j in self.joints if m.jnt_type[j] == BALL]:
            names = ", ".join(m.joint(j).name or "without a name" for j in balls)
            raise ImportProblem(
                f"A ball joint isn't supported: {names}. Three hinges in the same place do the same."
            )
        self.name_of = {
            j: self.unique(m.joint(j).name or f"{m.body(m.jnt_bodyid[j]).name}_joint")
            for j in self.joints
        }
        rest = mujoco.MjData(m)
        if m.nkey:
            home = next((k for k in range(m.nkey) if "home" in m.key(k).name), 0)
            mujoco.mj_resetDataKeyframe(m, rest, home)
        mujoco.mj_kinematics(m, rest)
        self.key = {j: float(rest.qpos[m.jnt_qposadr[j]]) for j in self.joints} if m.nkey else {}
        # The body starts level and facing ahead, however it was drawn
        turn = np.zeros(4)
        mujoco.mju_axisAngle2Quat(turn, np.array([0.0, 0.0, 1.0]), -math.radians(front))
        self.upright = upright = np.zeros(4)
        mujoco.mju_mulQuat(upright, turn, self._level(rest.xquat[trunk]))
        self.simplified = source.simplified
        self.shapes: dict[tuple[int, bool], str] = {}
        self.new: dict[int, Any] = {}
        for b in self.bodies:
            self._add_body(b, trunk, upright)
        self._add_links()

    @staticmethod
    def _level(quat: np.ndarray) -> np.ndarray:
        """Leave out where it faced. That is only where someone put it."""
        axes = np.zeros(9)
        mujoco.mju_quat2Mat(axes, quat)
        axes = axes.reshape(3, 3)
        if abs(axes[2, 0]) > 0.7:  # x points up or down, so it was drawn lying. Keep all of it
            return quat.copy()
        back, out = np.zeros(4), np.zeros(4)
        facing = math.atan2(axes[1, 0], axes[0, 0])
        mujoco.mju_axisAngle2Quat(back, np.array([0.0, 0.0, 1.0]), -facing)
        mujoco.mju_mulQuat(out, back, quat)
        return out

    def unique(self, name: str) -> str:
        base = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "part"
        new, n = base, 2
        while new in self.taken:
            new, n = f"{base}_{n}", n + 1
        self.taken.add(new)
        return new

    def _add_body(self, b: int, trunk: int, upright: np.ndarray) -> None:
        m, first = self.m, b == trunk
        parent = self.spec.worldbody if first else self.new[int(m.body_parentid[b])]

        def placed(pos, quat, moves: bool):
            if not moves:
                return pos, quat
            p, q = np.zeros(3), np.zeros(4)
            mujoco.mju_rotVecQuat(p, pos, upright)
            mujoco.mju_mulQuat(q, upright, quat)
            return p, q

        body = parent.add_body(name=self.unique(m.body(b).name or "body"))
        if not first:
            turned = int(m.body_parentid[b]) == trunk
            body.pos, body.quat = placed(m.body_pos[b], m.body_quat[b], turned)
        self.new[b] = body
        body.mass = m.body_mass[b]
        body.ipos, body.iquat = placed(m.body_ipos[b], m.body_iquat[b], first)
        body.inertia = m.body_inertia[b]
        body.explicitinertial = True
        if first:
            body.add_freejoint(name=self.unique("root"))
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]) if not first else ():
            d = int(m.jnt_dofadr[j])
            limited = bool(m.jnt_limited[j])
            body.add_joint(
                name=self.name_of[j],
                type=mujoco.mjtJoint(int(m.jnt_type[j])),
                pos=m.jnt_pos[j],
                axis=m.jnt_axis[j],
                range=m.jnt_range[j] if limited else [0, 0],
                limited=limited,
                ref=m.qpos0[m.jnt_qposadr[j]],
                stiffness=[m.jnt_stiffness[j], 0, 0],
                springref=m.qpos_spring[m.jnt_qposadr[j]],
                damping=[m.dof_damping[d], 0, 0],
                frictionloss=m.dof_frictionloss[d],
                armature=m.dof_armature[d],
            )
        shapes = range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
        solid = [g for g in shapes if m.geom_contype[g] or m.geom_conaffinity[g]]
        seen = [g for g in shapes if g not in solid and m.geom_group[g] < 3]
        if not seen and not solid:
            seen = list(shapes)
        # What isn't drawn separately is drawn as it touches things
        for g in seen + solid:
            touches = g in solid
            if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_HFIELD):
                continue
            pos, quat = placed(m.geom_pos[g], m.geom_quat[g], first)
            colour = m.geom_rgba[g]
            if m.geom_matid[g] >= 0 and np.allclose(colour, [0.5, 0.5, 0.5, 1]):
                colour = m.mat_rgba[m.geom_matid[g]]
            if np.allclose(colour, [0.5, 0.5, 0.5, 1]):
                colour = np.array(GREY)
            geom = body.add_geom(
                name=self.unique(m.geom(g).name or f"{body.name}_{'hull' if touches else 'look'}"),
                type=mujoco.mjtGeom(int(m.geom_type[g])),
                pos=pos,
                quat=quat,
                rgba=[*colour[:3], 1.0 if colour[3] > 0.9 else max(0.15, colour[3])],
                mass=0,
                contype=1 if touches else 0,
                conaffinity=1 if touches else 0,
                group=_SOLID if touches and seen else _SEEN,
                friction=m.geom_friction[g],
                condim=max(3, int(m.geom_condim[g])),
            )
            if m.geom_type[g] == MESH:
                geom.meshname = self._shape(int(m.geom_dataid[g]), touches and bool(seen))
            else:
                geom.size = m.geom_size[g]

    def _shape(self, mesh: int, hidden: bool) -> str:
        """A copy of a shape, not finer than anyone can see, or feel when nobody sees it."""
        hidden = hidden and self.m.mesh_facenum[mesh] > 2_000
        if (mesh, hidden) not in self.shapes:
            m = self.m
            points = m.mesh_vert[m.mesh_vertadr[mesh] :][: m.mesh_vertnum[mesh]]
            faces = m.mesh_face[m.mesh_faceadr[mesh] :][: m.mesh_facenum[mesh]]
            triangles = points[faces].astype(np.float64)
            busy = max(1, m.nmesh / 12)
            most = 2_000 if hidden else int(max(3_000, 25_000 / busy))
            less = lighter(triangles, most)
            self.simplified |= len(less) < len(triangles) and not hidden
            name = self.unique(f"shape{len(self.shapes)}")
            self.spec.assets[f"shapes/{name}.stl"] = write_stl(less)
            self.spec.add_mesh(name=name, file=f"{name}.stl", maxhullvert=64)
            self.shapes[mesh, hidden] = name
        return self.shapes[mesh, hidden]

    def _add_links(self) -> None:
        """Joints that follow another, and closed loops."""
        m = self.m
        names = {b: self.new[b].name for b in self.bodies}
        old = {m.joint(j).name: self.name_of[j] for j in self.joints}
        self.following = set()
        for e in range(m.neq):
            kind, a, b = int(m.eq_type[e]), int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
            if kind == mujoco.mjtEq.mjEQ_JOINT and a in self.name_of and b in self.name_of:
                self._follow(self.name_of[a], self.name_of[b], m.eq_data[e])
            elif (
                kind in (mujoco.mjtEq.mjEQ_CONNECT, mujoco.mjtEq.mjEQ_WELD)
                and m.eq_objtype[e] == mujoco.mjtObj.mjOBJ_BODY
                and a in names
                and b in names
            ):
                self.spec.add_equality(
                    type=mujoco.mjtEq(kind),
                    objtype=mujoco.mjtObj.mjOBJ_BODY,
                    name1=names[a],
                    name2=names[b],
                    data=m.eq_data[e],
                    solref=m.eq_solref[e],
                    solimp=m.eq_solimp[e],
                )
        for name, leader, factor, start in self.source.follows:
            if name in old and leader in old:
                self._follow(old[name], old[leader], np.array([start, factor, *[0.0] * 9]))
        for x in range(m.nexclude):
            a, b = int(m.exclude_signature[x]) >> 16, int(m.exclude_signature[x]) & 0xFFFF
            if a in names and b in names:
                self.spec.add_exclude(bodyname1=names[a], bodyname2=names[b])

    def _follow(self, name: str, leader: str, data: np.ndarray) -> None:
        self.following.add(name)
        self.spec.add_equality(
            type=mujoco.mjtEq.mjEQ_JOINT,
            objtype=mujoco.mjtObj.mjOBJ_JOINT,
            name1=name,
            name2=leader,
            data=data,
        )


# Working out what it is


def _corners(m: mujoco.MjModel, g: int) -> np.ndarray:
    """Points on the outside of a shape, seen from its own centre."""
    kind, size = int(m.geom_type[g]), m.geom_size[g]
    if kind == MESH:
        mesh = int(m.geom_dataid[g])
        return m.mesh_vert[m.mesh_vertadr[mesh] :][: m.mesh_vertnum[mesh]].astype(float)
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size
    around = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ring = np.stack([np.cos(around), np.sin(around), 0 * around], axis=1)
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        rim = ring * size[0]
        return np.concatenate([rim + [0, 0, size[1]], rim - [0, 0, size[1]]])
    up = np.linspace(-np.pi / 2, np.pi / 2, 33)
    ball = np.concatenate([ring * np.cos(a) + [0, 0, np.sin(a)] for a in up])
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return ball * size[0] + np.sign(ball[:, 2:]) * [0, 0, size[1]]
    return ball * (size if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID else size[0])


class _Study:
    """Measures the new model in some pose. The body is level, with its centre at zero."""

    def __init__(self, spec: mujoco.MjSpec):
        self.m = _compile(spec)
        self.d = mujoco.MjData(self.m)
        self.points = [_corners(self.m, g) for g in range(self.m.ngeom)]
        self.solid = [g for g in range(self.m.ngeom) if self.m.geom_contype[g]]
        self.joints = list(range(1, self.m.njnt))
        self.pose({})

    def pose(self, angles: Mapping[int, float]) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        for j, q in angles.items():
            self.d.qpos[self.m.jnt_qposadr[j]] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def outside(self, g: int) -> np.ndarray:
        return self.points[g] @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]

    def lowest(self, g: int) -> float:
        up = self.d.geom_xmat[g].reshape(3, 3)[2]
        return float((self.points[g] @ up).min() + self.d.geom_xpos[g, 2])

    def tip(self, g: int) -> np.ndarray:
        """The place where this shape would touch the floor."""
        points = self.outside(g)
        near = points[:, 2] < points[:, 2].min() + 0.003
        return np.array([*points[near][:, :2].mean(axis=0), points[:, 2].min()])

    def ground(self) -> float:
        return min(self.lowest(g) for g in self.solid)

    def size(self) -> np.ndarray:
        everything = np.concatenate([self.outside(g) for g in range(self.m.ngeom)])
        return np.ptp(everything, axis=0)

    def axis(self, j: int) -> np.ndarray:
        return self.d.xaxis[j].copy()

    def shapes_of(self, body: int) -> list[int]:
        return [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == body]

    def carried(self, body: int) -> list[int]:
        """A body and everything that hangs on it."""
        return [b for b in range(1, self.m.nbody) if b == body or body in _ancestors(self.m, b)]


@dataclass
class _Wheel:
    joint: int
    radius: float
    half_width: float
    centre: np.ndarray  # as its body sees it
    axis: np.ndarray


def _wheel(s: _Study, j: int, ground: float) -> _Wheel | None:
    """Is this joint the axle of a wheel on the floor?"""
    m, body = s.m, int(s.m.jnt_bodyid[j])
    if m.jnt_type[j] != HINGE or abs(s.axis(j)[2]) > 0.35:
        return None
    if m.jnt_limited[j] and np.ptp(m.jnt_range[j]) < 4 * math.pi:
        return None
    named = "wheel" in m.joint(j).name.lower() or "wheel" in m.body(body).name.lower()
    shapes = [g for g in s.shapes_of(body) if g in s.solid] or s.shapes_of(body)
    if not shapes or any(m.body_parentid[b] == body and m.body_jntnum[b] for b in range(m.nbody)):
        return None
    axis = m.jnt_axis[j] / np.linalg.norm(m.jnt_axis[j])
    points = []
    for g in shapes:
        turn = np.zeros(9)
        mujoco.mju_quat2Mat(turn, m.geom_quat[g])
        points.append(s.points[g] @ turn.reshape(3, 3).T + m.geom_pos[g])
    inside = np.concatenate(points) - m.jnt_pos[j]
    along = inside @ axis
    across = inside - along[:, None] * axis
    u = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.8 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    flat = np.stack([across @ u, across @ v], axis=1)
    span = np.ptp(flat, axis=0)
    radius = float(np.linalg.norm(flat, axis=1).max())
    middle = (flat.max(axis=0) + flat.min(axis=0)) / 2
    loose = 0.3 if named else 0.12
    round_ = abs(span[0] - span[1]) < loose * span.max() and np.linalg.norm(middle) < loose * radius
    down = float(s.d.xanchor[j][2]) - radius
    if not round_ or down > ground + 0.35 * radius:
        return None
    half = float(np.ptp(along)) / 2
    centre = m.jnt_pos[j] + axis * float(along.max() + along.min()) / 2
    return _Wheel(j, radius, max(half, 0.05 * radius), centre, axis)


def _describe(names: list[str]) -> str:
    """What a group of joints or bodies have in common, in plain words."""
    split = [re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", n) for n in names]
    common = [w for w in split[0] if all(w in other for other in split)] or split[0]
    dull = {"joint", "link", "motor", "actuator", "body", "visual", "collision", "hull", "look"}
    words = [w for w in common if w.lower() not in dull] or common
    side = {
        "fl": "front left", "lf": "front left", "fr": "front right", "rf": "front right",
        "rl": "rear left", "hl": "rear left", "lh": "rear left", "bl": "rear left",
        "rr": "rear right", "hr": "rear right", "rh": "rear right", "br": "rear right",
        "l": "left", "r": "right",
    }  # fmt: skip
    plain = [side.get(w.lower(), w.lower()) for w in words]
    return " ".join(plain) or "part"


def _limb(name: str, joints: list[str]) -> str:
    """Say 'left leg' when all that the joints have in common is their side."""
    side = " ".join(w for w in name.split() if w in ("left", "right", "front", "rear"))
    if len(joints) < 2 or not side:
        return name
    parts = " ".join(joints).lower()
    if any(w in parts for w in ("shoulder", "elbow", "wrist")):
        return f"{side} arm"
    legs = any(w in parts for w in ("hip", "knee", "ankle"))
    return f"{side} leg" if legs and name in ("left", "right") else name


def _groups(s: _Study, motors: list[int]) -> dict[str, list[int]]:
    """The motors of each leg, arm or wheel. A new group starts wherever the machine branches."""
    m = s.m
    jointed = [b for b in range(2, m.nbody) if m.body_jntnum[b]]
    above = {b: next((a for a in _ancestors(m, b) if a in jointed), 1) for b in jointed}
    branches = {a for a in above.values() if list(above.values()).count(a) > 1} | {1}
    groups: dict[int, list[int]] = {}
    for j in motors:
        b = int(m.jnt_bodyid[j])
        while above[b] not in branches:
            b = above[b]
        groups.setdefault(b, []).append(j)
    out: dict[str, list[int]] = {}
    for body, group in groups.items():
        names = [m.joint(j).name for j in group]
        name = _describe(names if len(names) > 1 else [*names])
        if name in out or len(name) < 2:
            name = _describe([m.body(body).name])
        name = _limb(name, names)
        base, n = name, 2
        while name in out:
            name, n = f"{base} {n}", n + 1
        out[name] = group
    return out


def _own_rest(s: _Study, key: Mapping[str, float]) -> dict[int, float]:
    """The pose it was drawn in, or the one its makers call home, moved inside what the joints allow."""
    out = {}
    for j in s.joints:
        q = key.get(s.m.joint(j).name, float(s.m.qpos0[s.m.jnt_qposadr[j]]))
        if s.m.jnt_limited[j]:
            low, high = s.m.jnt_range[j]
            edge = 0.05 * (high - low)
            q = min(max(q, low + edge), high - edge) if not low <= q <= high else q
        out[j] = q
    return out


def _tips(s: _Study, ground: float, wheels: set[int]) -> dict[int, int]:
    """The end of every leg: its last body, and the shape on it that reaches lowest."""
    m, found = s.m, {}
    height = max(1e-6, -ground)
    for b in range(2, m.nbody):
        if b in wheels or any(p == b for p in m.body_parentid[1:]):
            continue
        chain = [b, *(a for a in _ancestors(m, b) if a != 1)]
        if not any(m.body_jntnum[c] for c in chain):
            continue
        solid = [g for g in s.solid if m.geom_bodyid[g] in chain]
        if solid:
            g = min(solid, key=s.lowest)
            if s.lowest(g) < ground + 0.25 * height:
                found[b] = g
    return found


def _top_of_leg(s: _Study, leg: list[int], foot: int) -> tuple[int, float]:
    """The joint a foot should stand under, and how much further out it should be.

    That is where the first long part begins. Above it, there may be a short part that sets the leg
    apart from the body. Legs that begin with an upright axle stand wide, like those of a spider.
    """
    chain = [j for j in s.joints if s.m.jnt_bodyid[j] in leg]
    places = [*(s.d.xanchor[j].copy() for j in chain), s.tip(foot)]
    parts = [float(np.linalg.norm(b - a)) for a, b in itertools.pairwise(places)]
    first = next(i for i, long in enumerate(parts) if long >= 0.4 * max(parts))
    wide = abs(s.axis(chain[0])[2]) > 0.7
    return chain[first], 0.35 * sum(parts) if wide else 0.0


def _find_pose(s: _Study, start: dict[int, float], tips: dict[int, int]) -> dict[int, float]:
    """A pose with every foot under its own hip and the knees a little bent. Found by trying many."""
    m = s.m
    legs = {b: [b, *(a for a in _ancestors(m, b) if a != 1)] for b in tips}
    free = [j for j in s.joints if any(m.jnt_bodyid[j] in chain for chain in legs.values())]
    if not free:
        return start
    limits = np.array(
        [m.jnt_range[j] if m.jnt_limited[j] else (start[j] - 1, start[j] + 1) for j in free]
    )
    low, high = limits.T
    edge = 0.1 * (high - low)
    low, high = np.maximum(low + edge, -2.2), np.minimum(high - edge, 2.2)
    swap = low > high
    low[swap], high[swap] = limits[swap].T
    hips, outward = {}, {}
    for b, g in tips.items():
        hips[b], outward[b] = _top_of_leg(s, legs[b], g)
    rng = np.random.default_rng(0)
    first = np.clip([start[j] for j in free], low, high)

    def measure(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s.pose(start | dict(zip(free, q, strict=True)))
        feet, tops = [], []
        for b, g in tips.items():
            feet.append(s.tip(g))
            top = s.d.xanchor[hips[b]].copy()
            away = top[:2] / (np.linalg.norm(top[:2]) or 1)
            top[:2] += outward[b] * away
            tops.append(top)
        return np.array(feet), np.array(tops)

    spots = rng.uniform(low, high, (400, len(free)))
    reach = max(float((t[:, 2] - f[:, 2]).max()) for f, t in map(measure, spots))
    if reach <= 0:
        return start

    def cost(q: np.ndarray) -> float:
        feet, tops = measure(q)
        away = feet[:, :2] - tops[:, :2]
        long = tops[:, 2] - feet[:, 2]
        uneven = np.ptp(feet[:, 2])
        belly = min(0.0, feet[:, 2].min() * -1 - 0.45 * reach)
        return float(
            4 * (away**2).sum() / reach**2
            + 3 * ((long / reach - 0.82) ** 2).sum()
            + 20 * (uneven / reach) ** 2
            + 20 * (belly / reach) ** 2
            + 0.05 * (((q - first) / (high - low)) ** 2).sum()
        )

    mean, spread = first.copy(), (high - low) / 3
    for _ in range(70):
        tries = np.clip(rng.normal(mean, spread, (48, len(free))), low, high)
        tries[0] = mean
        best = tries[np.argsort([cost(q) for q in tries])[:10]]
        mean, spread = best.mean(axis=0), 0.6 * best.std(axis=0) + 0.35 * spread
    return start | {j: round(float(q), 3) for j, q in zip(free, mean, strict=True)}


# Motors


@dataclass
class _Motor:
    """What the file says about the motor of a joint."""

    force: float = 0.0  # 0: it doesn't say
    stiff: float = 0.0


def _said(m: mujoco.MjModel, clean: _Clean) -> tuple[dict[str, _Motor], bool]:
    """The motors in the file, by joint. The second value tells if tendons or muscles were left out."""
    out: dict[str, _Motor] = {}
    odd = False
    for a in range(m.nu):
        target, kind = int(m.actuator_trnid[a, 0]), int(m.actuator_trntype[a])
        if kind not in (mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtTrn.mjTRN_JOINTINPARENT):
            odd |= kind != mujoco.mjtTrn.mjTRN_SITE
            continue
        if target not in clean.name_of:
            continue
        gear = abs(float(m.actuator_gear[a, 0])) or 1.0
        gain, holds = float(m.actuator_gainprm[a, 0]), -float(m.actuator_biasprm[a, 1])
        force = 0.0
        if m.actuator_forcelimited[a]:
            force = float(np.abs(m.actuator_forcerange[a]).max()) * gear
        elif holds <= 0 and m.actuator_ctrllimited[a] and not m.actuator_biasprm[a, 2]:
            force = float(np.abs(m.actuator_ctrlrange[a]).max()) * gain * gear
        out[clean.name_of[target]] = _Motor(force, max(0.0, holds) * gear * gear)
    for j in clean.joints:
        name = clean.name_of[j]
        if m.jnt_actfrclimited[j]:
            most = float(np.abs(m.jnt_actfrcrange[j]).max())
            if name in out:
                out[name].force = min(most, out[name].force or most)
            elif not m.nu:
                out[name] = _Motor(most)
    return out, odd


def _round(x: float, digits: int = 3) -> float:
    return float(f"{x:.{digits}g}")


# All of it together


def bring_in(
    files: Mapping[str, bytes],
    machines: Path,
    *,
    model: str = "",
    name: str = "",
    kind: str = "",
    front: int = 0,
    strength: float = 1.0,
    replace: str = "",
) -> dict[str, Any]:
    """Make a machine folder from these files. Returns what was found, and what to know about it."""
    files = unpack(files)
    choices = _candidates(files)
    chosen = model if model in choices else choices[0]
    if kind not in ("", "legs", "wheels", "rotors"):
        raise ImportProblem("It has to be a machine with legs, wheels or rotors.")
    if front not in (0, 90, 180, 270) or not 0.1 <= strength <= 10:
        raise ImportProblem("These settings make no sense.")
    maker = _Maker(files, chosen, kind, front, strength)
    title = " ".join(name.split())[:60] or maker.title
    Path(machines).mkdir(parents=True, exist_ok=True)
    id = replace if replace and (Path(machines) / replace).is_dir() else _free_id(title, machines)
    with tempfile.TemporaryDirectory(dir=machines, prefix=".new-") as work:
        folder = Path(work) / id
        maker.write(folder, title)
        try:
            robot = load_folder(folder)
            robot.build_model()
        except (MachineError, ValueError) as e:
            raise ImportProblem(f"It can't be used: {_plain(e)}") from None
        notes = maker.notes + _try_it(robot)
        (folder / "notes.json").write_text(json.dumps(notes, indent=1), encoding="utf8")
        target = Path(machines) / id
        if target.exists():
            kept = target / "brains"
            if kept.is_dir():
                shutil.copytree(kept, folder / "brains", dirs_exist_ok=True)
            shutil.rmtree(target)
        shutil.move(folder, target)
    return {
        "id": id,
        "name": title,
        "kind": robot.kind,
        "model": chosen,
        "models": choices,
        "notes": notes,
    }


def _free_id(title: str, machines: Path) -> str:
    base = _slug(title) or "machine"
    if base in ("drone", "rover", "unitree-go1") or re.fullmatch(
        r"con|prn|aux|nul|(com|lpt)\d", base
    ):
        base = f"my-{base}"
    id, n = base, 2
    while (Path(machines) / id).exists():
        id, n = f"{base}-{n}", n + 1
    return id


class _Maker:
    def __init__(self, files, chosen: str, kind: str, front: int, strength: float):
        root = _parse(chosen, files[chosen])
        assets = _Assets(files, chosen)
        source = (_read_urdf if root.tag == "robot" else _read_mjcf)(root, assets)
        source.simplified = assets.simplified
        original, trunk = _loosen(source)
        self.source, self.strength = source, strength
        self.notes: list[dict[str, str]] = []
        self.clean = clean = _Clean(original, trunk, source, front)
        generic = {"", "mujoco model", "robot", "scene", "model"}
        stem = PurePosixPath(chosen).stem
        said = source.title if source.title.lower() not in generic else stem
        self.title = " ".join(re.sub(r"[_\-]+", " ", said).split())[:60] or "Machine"
        self.title = self.title[0].upper() + self.title[1:]
        licence = next((n for n in files if _is_licence(n)), None)
        self.licence = files[licence].decode("utf8", "replace")[:20_000] if licence else ""

        if not any(g.contype for g in clean.spec.geoms):
            for g in clean.spec.geoms:
                g.contype = g.conaffinity = 1
            self.note(
                "note", "The file has no shapes for touching things, so what you see is used."
            )
        if not list(clean.spec.geoms):
            raise ImportProblem("It has no shapes, so there is nothing to see or to stand on.")
        self.said, odd = _said(original, clean)
        if odd:
            self.note("note", "Its tendons or muscles were replaced by a motor in each joint.")
        s = _Study(clean.spec)
        self.mass = float(s.m.body_mass.sum())
        self.rest = _own_rest(s, {clean.name_of[j]: q for j, q in clean.key.items()})
        s.pose(self.rest)
        self.s = s
        wheels = {}
        for j in s.joints:
            if found := _wheel(s, j, s.ground()):
                wheels[j] = found
        rotors = self._rotor_places(original, trunk)
        if not kind:
            if len(rotors) >= 3 and not wheels:
                kind = "rotors"
            else:
                other = [j for j in s.joints if j not in wheels and self._driven(j)]
                kind = "wheels" if wheels and len(other) <= 2 * len(wheels) else "legs"
        if kind != "rotors" and not s.joints:
            raise ImportProblem("It has no joints, so nothing on it can move.")
        if kind == "rotors" and not rotors:
            raise ImportProblem(
                "No rotors were found. The app looks for parts with prop, rotor or blade in their name."
            )
        self.kind = kind
        {"rotors": self._make_rotors, "wheels": self._make_mover, "legs": self._make_mover}[kind](
            rotors if kind == "rotors" else wheels
        )
        self._finish()

    def note(self, level: str, text: str) -> None:
        self.notes.append({"level": level, "text": text})

    def _driven(self, j: int) -> bool:
        name = self.s.m.joint(j).name
        body = self.s.m.body(self.s.m.jnt_bodyid[j]).name
        if name in self.clean.following or _NOT_DRIVEN.search(name) or _NOT_DRIVEN.search(body):
            return False
        if self.source.urdf:
            known = {re.sub(r"[^A-Za-z0-9_]+", "_", n).strip("_") for n in self.source.driven}
            return not known or name in known
        return not self.said or name in self.said

    # Legs and wheels

    def _make_mover(self, wheels: dict[int, _Wheel]) -> None:
        s, m = self.s, self.s.m
        driven = [j for j in s.joints if self._driven(j)]
        if self.kind == "wheels":
            wheels = {j: w for j, w in wheels.items() if not self._trails(j, w)}
        else:
            wheels = {j: w for j, w in wheels.items() if j in driven}
        turning = [j for j in driven if j in wheels]
        holding = [j for j in driven if j not in wheels]
        if self.kind == "wheels" and not turning:
            raise ImportProblem("No driven wheels were found on it.")
        if not driven:
            raise ImportProblem("None of its joints has a motor.")
        if len(driven) > MOST_MOTORS:
            raise ImportProblem(
                f"It has {len(driven)} motors. The most the app can take is {MOST_MOTORS}."
            )
        guessed = self.source.urdf and not self.source.driven or not (self.source.urdf or self.said)
        if guessed:
            self.note(
                "note", "The file doesn't say which joints have a motor, so each one got one."
            )

        ground = s.ground()
        rolling = {int(m.jnt_bodyid[j]) for j in wheels}
        tips = _tips(s, ground, rolling) if self.kind == "legs" else {}
        if tips and not self.clean.key and not self._stands_well(tips):
            self.rest = _find_pose(s, self.rest, tips)
            s.pose(self.rest)
            tips = _tips(s, s.ground(), rolling) or tips
            self.note("note", "The app worked out a pose for it to stand in.")
        ground = s.ground()
        self.height = -ground
        reach = max(self.height, 0.02)
        weight = self.mass * 9.81
        groups = _groups(s, driven)
        spec = self.clean.spec
        joint_of = {j.name: j for j in spec.joints}

        # How hard a motor has to work: what one leg carries, across the length of the leg
        load = weight * reach / max(2, len(tips) or 4)
        unknown = capped = False
        self.motors: list[tuple[str, float]] = []  # joint, and what an action of 1 does
        for j in holding:
            name, said = m.joint(j).name, self.said.get(m.joint(j).name, _Motor())
            carries = weight if m.jnt_type[j] == SLIDE else load
            share = min(1.0, self._weight_on(j) / max(1e-9, self.mass) * 4) if not self._to_floor(j, tips) else 1.0  # fmt: skip
            force = said.force
            if not force:
                force, unknown = 2.5 * carries * max(0.1, share), True
            elif force > 12 * carries:
                force, capped = 12 * carries, True
            force *= self.strength
            stiff = min(said.stiff * self.strength, 4 * force) if said.stiff else force
            if len(tips) > 2 and self._to_floor(j, tips):
                stiff = max(stiff, 4 * load)  # or the legs fold under its weight
            if m.jnt_type[j] == SLIDE:
                stiff = 20 * force
            joint = joint_of[name]
            least = stiff / _FAST**2
            joint.armature = max(joint.armature, least)
            joint.actfrclimited = False
            joint.damping = [min(joint.damping[0], 0.1 * stiff / _FAST), 0, 0]
            a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.set_to_position(kp=_round(stiff), kv=_round(4 * stiff / _FAST))
            a.forcelimited, a.forcerange = True, [-_round(force), _round(force)]
            swing = 0.25
            if m.jnt_type[j] == SLIDE:
                swing = 0.25 * float(np.ptp(m.jnt_range[j])) or 0.02
            elif m.jnt_limited[j]:
                swing = min(swing, 0.5 * float(np.ptp(m.jnt_range[j])))
            self.motors.append((name, _round(swing)))
        slowest = min((w.radius for j, w in wheels.items() if j in turning), default=0.1)
        self.speed = min(2.0, max(0.2, math.sqrt(slowest / 0.08)))
        for j in turning:
            w, name = wheels[j], m.joint(j).name
            usual = weight * w.radius / len(turning)
            force = self.said.get(name, _Motor()).force
            if not force:
                force, unknown = 2.5 * usual, True
            elif force > 8 * usual:
                force, capped = 8 * usual, True
            force *= self.strength
            joint = joint_of[name]
            fastest = 0.4 * self.speed / w.radius
            joint.damping = [min(joint.damping[0], 0.02 * force / fastest), 0, 0]
            joint.frictionloss = min(joint.frictionloss, 0.1 * force)
            joint.armature = max(
                joint.armature, 0.3 * (self.mass / len(turning)) * w.radius**2 * 0.2
            )
            joint.actfrclimited = False
            a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.set_to_velocity(kv=_round(0.8 * force / fastest))
            a.forcelimited, a.forcerange = True, [-_round(force), _round(force)]
            ahead = 1 if s.axis(j)[1] >= 0 else -1  # so that more is always forwards
            self.motors.append((name, _round(ahead * fastest)))
        if unknown:
            self.note("note", "The file doesn't say how strong its motors are. The strength is an estimate from its weight and size, not a measurement.")  # fmt: skip
        if capped:
            self.note("note", "The file gives some motors far more strength than it could use, so they got less.")  # fmt: skip
        for w in wheels.values():
            self._smooth(w)
        self._ground_parts(wheels, tips)
        self.limbs = {g: [m.joint(j).name for j in js] for g, js in groups.items()}
        self.turning = [m.joint(j).name for j in turning]

        n, legs = len(driven), len(tips)
        if self.kind == "wheels":
            steer = [j for j in holding if abs(s.axis(j)[2]) > 0.7]
            more = f", {len(steer)} motors that steer" if steer else ""
            rest = len(holding) - len(steer)
            more += f" and {rest} other motors" if rest else ""
            self.note("good", f"Found {len(turning)} driven wheels{more}.")
            self.steering = [self.speed, 0.0, _round(min(2.0, max(0.5, self.speed / max(0.3, 2 * float(s.size()[1])))), 2)]  # fmt: skip
        else:
            on = f" on {legs} legs" if legs > 1 else " on 1 leg" if legs else ""
            also = f", {len(turning)} of them in wheels" if turning else ""
            self.note("good", f"Found {n} motors{on}{also}.")
            pace = _round(min(1.5, max(0.1, 0.6 * math.sqrt(9.81 * reach))), 2)
            self.steering = [pace, _round(0.5 * pace, 2), 1.0]

    def _weight_on(self, j: int) -> float:
        return float(self.s.m.body_subtreemass[self.s.m.jnt_bodyid[j]])

    def _to_floor(self, j: int, tips: Mapping[int, int]) -> bool:
        """Does this joint carry the machine? A joint in a leg does, one in a hand doesn't."""
        m, b = self.s.m, int(self.s.m.jnt_bodyid[j])
        return any(b == t or b in _ancestors(m, t) for t in tips)

    def _trails(self, j: int, w: _Wheel) -> bool:
        """A wheel that swings behind its own pivot isn't driven, like on an office chair."""
        m, name = self.s.m, self.s.m.joint(j).name
        if name in self.said and m.njnt:
            return False
        for a in _ancestors(m, int(m.jnt_bodyid[j])):
            for k in range(m.body_jntadr[a], m.body_jntadr[a] + m.body_jntnum[a]):
                if k > 0 and abs(self.s.axis(k)[2]) > 0.9 and not m.jnt_limited[k]:
                    apart = self.s.d.xanchor[k][:2] - self.s.d.xanchor[j][:2]
                    return bool(np.linalg.norm(apart) > 0.1 * w.radius)
        return not self._driven(j)

    def _stands_well(self, tips: Mapping[int, int]) -> bool:
        """Is the pose it was drawn in one to stand in, with the feet below the hips?"""
        s, m = self.s, self.s.m
        if any(m.jnt_limited[j] and not m.jnt_range[j][0] <= m.qpos0[m.jnt_qposadr[j]] <= m.jnt_range[j][1] for j in s.joints):  # fmt: skip
            return False
        low = [s.lowest(g) for g in tips.values()]
        trunk = min((s.lowest(g) for g in s.solid if m.geom_bodyid[g] == 1), default=0.0)
        height = -min(low)
        if np.ptp(low) > 0.05 * height or trunk < min(low) + 0.3 * height:
            return False
        if len(tips) < 3:
            return True  # drawn upright. Bending two legs would only make it tip over
        for b, g in tips.items():
            top = [c for c in [b, *_ancestors(m, b)] if c != 1 and m.body_jntnum[c]][-1]
            hip = s.d.xanchor[m.body_jntadr[top]]
            if np.linalg.norm(s.tip(g)[:2] - hip[:2]) > 0.6 * height:
                return False
        return True

    def _smooth(self, w: _Wheel) -> None:
        """A wheel made of flat pieces rattles, so it touches the floor as a cylinder."""
        s, m = self.s, self.s.m
        body = int(m.jnt_bodyid[w.joint])
        geoms = {g.name: g for g in self.clean.spec.geoms}
        mine = [m.geom(g).name for g in s.shapes_of(body)]
        solid = [n for n in mine if geoms[n].contype]
        kinds = {int(geoms[n].type) for n in solid}
        good = {int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_SPHERE)}
        if len(solid) == 1 and kinds <= good:
            geoms[solid[0]].friction = [0.9, 0.005, 0.0001]
            geoms[solid[0]].priority = 1
            return
        for n in solid:
            geoms[n].contype = geoms[n].conaffinity = 0
            if geoms[n].group == _SOLID:
                self.clean.spec.delete(geoms[n])
        quat = np.zeros(4)
        mujoco.mju_quatZ2Vec(quat, w.axis)
        spec_body = next(b for b in self.clean.spec.bodies if b.name == m.body(body).name)
        spec_body.add_geom(
            name=self.clean.unique(f"{m.body(body).name}_tyre"),
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[w.radius, w.half_width, 0],
            pos=w.centre,
            quat=quat,
            mass=0,
            group=_SOLID,
            friction=[0.9, 0.005, 0.0001],
            priority=1,
        )

    def _ground_parts(self, wheels: Mapping[int, _Wheel], tips: Mapping[int, int]) -> None:
        """What is meant to touch the floor: wheels or feet, and what may touch it besides."""
        self.s = s = _Study(self.clean.spec)
        s.pose(self.rest)
        m, ground = s.m, s.ground()
        self.height = -ground
        geoms = {g.name: g for g in self.clean.spec.geoms}
        self.ground: dict[str, str] = {}
        self.skids: list[str] = []

        def add(name: str, geom: str) -> None:
            base, n = name, 2
            while name in self.ground:
                name, n = f"{base} {n}", n + 1
            self.ground[name] = geom

        bodies = [int(m.jnt_bodyid[j]) for j in wheels if self._driven(j)]
        for b in bodies:
            solid = [g for g in s.solid if m.geom_bodyid[g] == b]
            if solid:
                add(_describe([m.body(b).name]), m.geom(min(solid, key=s.lowest)).name)
        for b in tips:
            leg = [b, *(a for a in _ancestors(m, b) if a != 1)]
            solid = [g for g in s.solid if m.geom_bodyid[g] in leg]
            low = min(solid, key=s.lowest)
            foot = [
                g
                for g in s.solid
                if m.geom_bodyid[g] == m.geom_bodyid[low]
                and s.lowest(g) < s.lowest(low) + 0.05 * self.height
            ]
            joints = [m.joint(j).name for j in s.joints if m.jnt_bodyid[j] in leg]
            add(_describe(joints), m.geom(low).name)
            self.skids += [m.geom(g).name for g in foot if g != low]
        near = 0.02 * self.height + 0.1 * min((w.radius for w in wheels.values()), default=0)
        for g in s.solid:
            name = m.geom(g).name
            if self.kind == "wheels" and name not in self.ground.values() and s.lowest(g) < ground + near:  # fmt: skip
                self.skids.append(name)
                if not any(m.jnt_bodyid[j] == m.geom_bodyid[g] for j in range(1, m.njnt)):
                    geoms[name].friction = [
                        0.05,
                        0.005,
                        0.0001,
                    ]  # it slides, or the wheels would drag it
                    geoms[name].priority = 1

    # Rotors

    def _rotor_places(self, original: mujoco.MjModel, trunk: int) -> list[np.ndarray]:
        """Where the propellers are, as the body sees them."""
        places: list[np.ndarray] = []
        d = mujoco.MjData(original)
        mujoco.mj_kinematics(original, d)
        lift = [
            int(original.actuator_trnid[a, 0])
            for a in range(original.nu)
            if original.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_SITE
            and abs(original.actuator_gear[a, 2]) > 0
        ]
        parts = [
            (original.site(x).name, d.site_xpos[x])
            for x in range(original.nsite)
            if x in lift or _ROTOR.search(original.site(x).name)
        ]
        if len(set(lift)) >= 3:
            parts = [(original.site(x).name, d.site_xpos[x]) for x in dict.fromkeys(lift)]
        elif len(parts) < 3:
            parts = [
                (original.body(b).name, d.xipos[b] if original.body_jntnum[b] else d.xpos[b])
                for b in self.clean.bodies
                if b != trunk and _ROTOR.search(original.body(b).name)
            ]
        if len(parts) < 3:
            parts = self.source.rotors
        for _, at in parts:
            place = np.zeros(3)
            mujoco.mju_rotVecQuat(place, _seen_from(d, trunk, at), self.clean.upright)
            if all(np.linalg.norm(place[:2] - p[:2]) > 0.01 for p in places):
                places.append(place)
        return places

    def _make_rotors(self, places: list[np.ndarray]) -> None:
        spec, s = self.clean.spec, self.s
        for e in list(spec.equalities):
            spec.delete(e)
        loose = [j for j in spec.joints if j.name in {s.m.joint(k).name for k in s.joints}]
        for j in loose:
            spec.delete(j)
        if [j for j in s.joints if not _ROTOR.search(s.m.joint(j).name + s.m.body(s.m.jnt_bodyid[j]).name)]:  # fmt: skip
            self.note(
                "note", "Its other joints were made stiff, because only the rotors are driven."
            )
        trunk = spec.worldbody.first_body()
        weight = self.mass * 9.81
        push = weight / len(places)
        centre = s.d.subtree_com[1][:2]
        around = np.array([math.atan2(*(p[:2] - centre)[::-1]) for p in places])
        order = list(np.argsort(around))
        width = 2 * max(float(np.linalg.norm(p[:2] - centre)) for p in places) or 0.2
        self.motors = []
        self.limbs = {}
        ways = {}
        for i, k in enumerate(order):
            x, y = places[k][:2] - centre
            name = f"rotor {'front' if x > 0.1 * width else 'rear' if x < -0.1 * width else 'side'} {'left' if y > 0 else 'right'}"  # fmt: skip
            base, n = name, 2
            while name in self.limbs:
                name, n = f"{base} {n}", n + 1
            motor = self.clean.unique(name.replace(" ", "_"))
            trunk.add_site(name=motor, pos=places[k], group=5)
            ways[motor] = 1 if i % 2 else -1
            a = spec.add_actuator(name=motor, target=motor, trntype=mujoco.mjtTrn.mjTRN_SITE)
            a.set_to_motor()
            a.gear = [0, 0, 1, 0, 0, ways[motor] * _round(0.1 * width)]
            a.ctrllimited, a.ctrlrange = True, [0, _round(2.5 * push * self.strength)]
            self.motors.append((motor, _round(0.3 * push * min(self.strength, 2))))
            self.limbs[name] = [motor]
        self.note("good", f"Found {len(places)} rotors.")
        self.note("note", "The rotors are simple: they push up, and they twist the body a little. Air and wind aren't simulated.")  # fmt: skip
        self.rest, self.ground, self.skids, self.turning = {}, {}, [], []
        self.height = 1.0
        self.steering = [1.0, 1.0, 1.0]

    # The rest

    def _finish(self) -> None:
        spec = self.clean.spec
        s = _Study(spec)
        s.pose(self.rest)
        solid = len(s.solid)
        mujoco.mj_forward(s.m, s.d)
        pairs = {
            tuple(sorted(int(s.m.geom_bodyid[g]) for g in s.d.contact.geom[c]))
            for c in range(s.d.ncon)
        }
        for a, b in pairs:
            if a != b:
                spec.add_exclude(bodyname1=s.m.body(a).name, bodyname2=s.m.body(b).name)
        if solid > 40:
            for g in spec.geoms:
                if g.contype:
                    g.conaffinity = 0
            self.note("note", f"Its own parts can pass through each other. With {solid} shapes, checking them all would make training very slow.")  # fmt: skip
        size = s.size()
        tall = float(size[2])
        long = float(max(size))
        self.note("good", f"It weighs {_round(self.mass)} kg and is {_length(tall)} tall.")
        if long > 8 or long < 0.03:
            self.note("warn", f"It is {_length(long)} long. If that is wrong, its shapes were probably saved in millimetres or inches.")  # fmt: skip
        if self.clean.simplified:
            self.note("note", "Some shapes had more detail than you can see. They were made simpler, so that it runs smoothly.")  # fmt: skip
        if self.source.bolted:
            self.note("warn", "It looks like a robot that is bolted down, such as an arm. The app trains machines that move around, so here it lies loose on the floor.")  # fmt: skip

    def write(self, folder: Path, title: str) -> None:
        spec, clean = self.clean.spec, self.clean
        spec.modelname = _slug(title) or "machine"
        (folder / "shapes").mkdir(parents=True)
        for name, data in spec.assets.items():
            (folder / name).write_bytes(data)
        try:
            spec.compile()
            text = spec.to_xml()
        except ValueError as e:
            raise ImportProblem(f"MuJoCo can't build it: {_plain(e)}") from None
        (folder / "machine.xml").write_text(text, encoding="utf8")
        if self.licence:
            (folder / "LICENSE").write_text(self.licence, encoding="utf8")
        first = next((x.strip() for x in self.licence.splitlines() if x.strip()), "")
        q = lambda x: json.dumps(x, ensure_ascii=False)
        names = [n for n, _ in self.motors]
        rest = {self.s.m.joint(j).name: v for j, v in self.rest.items()}
        offsets = [0.0 if n in self.turning else round(rest.get(n, 0.0), 4) for n in names]
        lines = [
            f"# Brought in on {date.today().isoformat()}. You can change anything here.",
            f"name = {q(title)}",
            f"kind = {q(self.kind)}",
            'model = "machine.xml"',
            f"body = {q(clean.spec.worldbody.first_body().name)}",
            f"height = {round(max(self.height, 0.002), 4)}  # metres from the floor to the centre of the body",
            f"licence = {q(first[:120] or 'Not stated in the files')}",
            f'imported = "{date.today().isoformat()}"',
        ]
        if self.skids:
            lines.append(f"skids = {q(self.skids)}  # may touch the floor too")
        lines += [
            "",
            "[motors]  # command = offset + scale * action",
            f"order = {q(names)}",
            f"offset = {q('hover' if self.kind == 'rotors' else offsets)}",
            f"scale = {[x for _, x in self.motors]}",
            "",
            "[rest_pose]  # angles in radians",
            *(
                f"{q(n)} = {round(v, 4)}"
                for n, v in rest.items()
                if abs(v) > 1e-6 and n not in self.turning
            ),
            "",
            "[ground]  # what is meant to touch the floor",
            *(f"{q(n)} = {q(g)}" for n, g in self.ground.items()),
            "",
            "[limbs]  # what can break, and its motors",
            *(f"{q(n)} = {q(ms)}" for n, ms in self.limbs.items()),
            "",
            "[steering]  # the fastest you can ask for: ahead and sideways in m/s, turning in rad/s",
            f"limits = {[float(x) for x in self.steering]}",
        ]
        (folder / "machine.toml").write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")


def _length(metres: float) -> str:
    return f"{metres:.1f} m" if metres >= 1 else f"{max(1, round(100 * metres))} cm"


def _try_it(robot) -> list[dict[str, str]]:
    """Let it hold still for a few seconds, and tell what happens."""
    from .brains import RestBrain
    from .simulation import Simulation

    sim = Simulation(robot, RestBrain(len(robot.motors)))
    for _ in range(round(3 / sim.decision_seconds)):
        sim.step()
    if not np.isfinite(sim.data.qpos).all() or np.abs(sim.data.qvel).max() > 200:
        text = "It shakes itself to pieces when it holds still. Something in the file is probably wrong, such as weights that are far too small."  # fmt: skip
        return [{"level": "warn", "text": text}]
    now = sim.status()
    if robot.flies:
        good = abs(now.height - robot.standing_height) < 0.2 and now.tilt_degrees < 10
        text = "It hovers by itself." if good else "It tips over in the air when all rotors push equally hard. Training has to teach it to balance."  # fmt: skip
        return [{"level": "good" if good else "note", "text": text}]
    if robot.kind == "wheels":
        good = now.tilt_degrees < 20
        text = "It rests on its wheels." if good else "It tips over when it does nothing. Training has to teach it to balance."  # fmt: skip
        return [{"level": "good" if good else "note", "text": text}]
    if now.tilt_degrees < 15 and now.height > 0.6 * robot.standing_height:
        return [{"level": "good", "text": "It stands by itself when it holds still."}]
    if not robot.feet:
        return [{"level": "note", "text": "It has nothing to stand on, so it lies on the floor."}]
    text = "It falls over when it only holds still. That is normal on one or two legs. Training has to teach it to balance."  # fmt: skip
    return [{"level": "note", "text": text}]
