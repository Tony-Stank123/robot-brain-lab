"""Bringing in machines made for other programs."""

import io
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from robotlab.brains import RestBrain
from robotlab.importer import ImportProblem, bring_in, unpack
from robotlab.robots import load_folder
from robotlab.simulation import Simulation

INERTIA = '<inertia ixx="{0}" iyy="{0}" izz="{0}" ixy="0" ixz="0" iyz="0"/>'


def link(name, shape="", mass=0.2, at="0 0 0", turn="0 0 0", collide=True):
    if not shape:
        return f'<link name="{name}"/>'
    where = f'<origin xyz="{at}" rpy="{turn}"/><geometry>{shape}</geometry>'
    solid = f"<collision>{where}</collision>" if collide else ""
    weight = f'<inertial><mass value="{mass}"/>{INERTIA.format(mass * 0.002)}</inertial>'
    return f'<link name="{name}"><visual>{where}</visual>{solid}{weight if mass else ""}</link>'


def joint(name, parent, child, at, kind="revolute", axis="0 1 0", limit="", more=""):
    limits = f"<limit {limit}/>" if limit else ""
    return (
        f'<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>'
        f'<origin xyz="{at}"/><axis xyz="{axis}"/>{limits}{more}</joint>'
    )


def urdf(*parts, name="thing"):
    return f'<?xml version="1.0"?><robot name="{name}">{"".join(parts)}</robot>'.encode()


def cart(axis="0 1 0", wheel='<cylinder radius="0.05" length="0.02"/>', on_floor=False):
    """Two driven wheels and a ball that slides, like most first robots."""
    base = "base_link"
    parts = [link(base, '<box size="0.24 0.16 0.06"/>', 2)]
    if on_floor:
        parts += [
            link("base_footprint"),
            joint("floor", "base_footprint", base, "0 0 0.05", "fixed"),
        ]
    for side, y in (("left", 0.1), ("right", -0.1)):
        parts += [
            link(f"{side}_wheel", wheel, 0.2, turn="1.5708 0 0"),
            joint(f"{side}_wheel_joint", base, f"{side}_wheel", f"0.05 {y} 0", "continuous", axis),
        ]
    parts += [
        link("caster", '<sphere radius="0.02"/>', 0.05),
        joint("caster_joint", base, "caster", "-0.09 0 -0.03", "fixed"),
    ]
    return urdf(*parts, name="My Cart")


def crawler(legs=4, knees="-2.6 -0.8"):
    """Legs all around. The knees can't be straight, like on most real robots."""
    parts = [link("trunk", '<box size="0.4 0.2 0.1"/>', 6)]
    low, high = knees.split()
    for i in range(legs):
        x = 0.18 * (1 - 2 * (i // 2) / max(1, (legs + 1) // 2 - 1)) if legs > 2 else 0
        side = 1 if i % 2 else -1
        n = f"leg{i + 1}"
        parts += [
            link(f"{n}_hip", '<sphere radius="0.03"/>', 0.4, collide=False),
            joint(f"{n}_hip_joint", "trunk", f"{n}_hip", f"{x} {0.12 * side} 0", axis="1 0 0",
                  limit='lower="-0.8" upper="0.8" effort="20" velocity="20"'),
            link(f"{n}_thigh", '<cylinder radius="0.02" length="0.2"/>', 0.6, "0 0 -0.1"),
            joint(f"{n}_thigh_joint", f"{n}_hip", f"{n}_thigh", f"0 {0.04 * side} 0",
                  limit='lower="-1" upper="3" effort="20" velocity="20"'),
            link(f"{n}_calf", '<cylinder radius="0.015" length="0.2"/>', 0.2, "0 0 -0.1"),
            joint(f"{n}_calf_joint", f"{n}_thigh", f"{n}_calf", "0 0 -0.2",
                  limit=f'lower="{low}" upper="{high}" effort="20" velocity="20"'),
        ]  # fmt: skip
    return urdf(*parts, name="crawler")


def car():
    """Front wheels that steer, back wheels that push."""
    parts = [link("chassis", '<box size="0.4 0.2 0.08"/>', 3)]
    wheel = '<cylinder radius="0.06" length="0.03"/>'
    for end, x in (("front", 0.15), ("rear", -0.15)):
        for side, y in (("left", 0.13), ("right", -0.13)):
            n, on = f"{end}_{side}", "chassis"
            if end == "front":
                parts += [
                    link(f"{n}_knuckle", '<sphere radius="0.01"/>', 0.05, collide=False),
                    joint(f"{n}_steer", "chassis", f"{n}_knuckle", f"{x} {y} -0.03", axis="0 0 1",
                          limit='lower="-0.6" upper="0.6" effort="3" velocity="5"'),
                ]  # fmt: skip
                on, x_, y_, z_ = f"{n}_knuckle", 0, 0, 0
            else:
                x_, y_, z_ = x, y, -0.03
            parts += [
                link(f"{n}_wheel", wheel, 0.3, turn="1.5708 0 0"),
                joint(f"{n}_wheel_joint", on, f"{n}_wheel", f"{x_} {y_} {z_}", "continuous"),
            ]
    return urdf(*parts, name="car")


def copter():
    parts = [link("base", '<box size="0.1 0.1 0.03"/>', 0.5)]
    for i, (x, y) in enumerate(((0.1, 0.1), (0.1, -0.1), (-0.1, -0.1), (-0.1, 0.1))):
        parts += [
            link(f"prop{i}", '<cylinder radius="0.04" length="0.005"/>', 0.01, collide=False),
            joint(f"prop{i}_joint", "base", f"prop{i}", f"{x} {y} 0.02", "fixed"),
        ]
    return urdf(*parts, name="copter")


def cube(size=0.1, text=False):
    """A cube as an STL file."""
    c = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]) * size - size / 2
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1)]
    faces += [(2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    if text:
        rows = "".join(
            "facet normal 0 0 0\nouter loop\n"
            + "".join(f"vertex {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in c[list(f)])
            + "endloop\nendfacet\n"
            for f in faces
        )
        return f"solid cube\n{rows}endsolid cube\n".encode()
    body = b"".join(struct.pack("<12fH", 0, 0, 0, *c[list(f)].ravel(), 0) for f in faces)
    return b"\0" * 80 + struct.pack("<I", len(faces)) + body


DAE = """<?xml version="1.0"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><unit meter="0.01"/><up_axis>Z_UP</up_axis></asset>
<library_effects><effect id="fx"><profile_COMMON><technique sid="c"><phong><diffuse><color>1 0.5 0 1</color></diffuse></phong></technique></profile_COMMON></effect></library_effects>
<library_materials><material id="orange"><instance_effect url="#fx"/></material></library_materials>
<library_geometries><geometry id="g"><mesh>
<source id="p"><float_array id="pa" count="12">0 0 0 10 0 0 0 10 0 0 0 10</float_array><technique_common><accessor source="#pa" count="4" stride="3"/></technique_common></source>
<vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
<polylist material="m" count="4"><input semantic="VERTEX" source="#v" offset="0"/><input semantic="NORMAL" source="#p" offset="1"/>
<vcount>3 3 3 3</vcount><p>0 0 2 0 1 0 0 0 1 0 3 0 0 0 3 0 2 0 1 0 2 0 3 0</p></polylist>
</mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id="s"><node><translate>1 0 0</translate><instance_geometry url="#g"><bind_material><technique_common><instance_material symbol="m" target="#orange"/></technique_common></bind_material></instance_geometry></node></visual_scene></library_visual_scenes>
<scene><instance_visual_scene url="#s"/></scene></COLLADA>"""


@pytest.fixture
def take(tmp_path, monkeypatch):
    """Bring something in, the way the app does, and get the machine back."""
    monkeypatch.setattr("robotlab.robots.YOURS", tmp_path)

    def run(files, **choices):
        if isinstance(files, bytes):
            files = {"robot.urdf": files}
        found = bring_in(files, tmp_path, **choices)
        return found, load_folder(tmp_path / found["id"])

    return run


def said(found, level=None):
    return " ".join(n["text"] for n in found["notes"] if level in (None, n["level"]))


def drive(robot, action, seconds=2.0):
    class Same(RestBrain):
        def act(self, obs):
            return torch.tensor([action], dtype=torch.float32)

    sim = Simulation(robot.id, Same(len(robot.motors)))
    for _ in range(int(seconds / sim.decision_seconds)):
        sim.step()
    return sim


# What it makes of them


@pytest.mark.parametrize("axis", ["0 1 0", "0 -1 0"])
def test_a_cart_with_two_wheels_drives_ahead(take, axis):
    _found, robot = take(cart(axis))
    assert (robot.kind, robot.name, robot.id) == ("wheels", "My Cart", "my-cart")
    assert robot.motors == ("left_wheel_joint", "right_wheel_joint")
    sim = drive(robot, [1.0, 1.0])
    assert sim.body_velocity()[0] > 0.2 and abs(sim.data.qvel[5]) < 0.1
    assert sim.status().feet_down == (True, True)
    assert not sim.ground_contact().other and not sim.ground_contact().trunk  # the ball may touch
    assert drive(robot, [-1.0, 1.0]).data.qvel[5] > 0.5  # turns to the left


def test_the_empty_link_on_the_floor_is_not_the_body(take):
    _, robot = take(cart(on_floor=True))
    assert robot.trunk == "base_link"
    assert robot.standing_height == pytest.approx(0.05, abs=0.005)


@pytest.mark.parametrize("legs", [4, 6])
def test_a_machine_with_legs_gets_a_pose_it_can_stand_in(take, legs):
    found, robot = take(crawler(legs))
    assert robot.kind == "legs" and len(robot.motors) == 3 * legs and len(robot.feet) == legs
    assert len(robot.limbs) == legs and all(len(m) == 3 for m in robot.limbs.values())
    knees = [q for j, q in zip(robot.joints, robot.standing_pose, strict=True) if "calf" in j]
    assert all(-2.6 < q < -0.8 for q in knees)
    status = drive(robot, [0.0] * len(robot.motors), 3).status()
    assert status.height > 0.6 * robot.standing_height and status.tilt_degrees < 10
    assert all(status.feet_down)
    assert "stands by itself" in said(found, "good")


def test_a_car_steers_with_one_kind_of_motor_and_drives_with_another(take):
    _, robot = take(car())
    assert robot.kind == "wheels" and len(robot.motors) == 6
    assert robot.motors[:2] == ("front_left_steer", "front_right_steer")
    assert robot.senses["joint_positions"] == 2  # the wheels go round for ever, so not theirs
    sim = drive(robot, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], 3)
    assert sim.data.qvel[5] > 0.1  # to the left
    assert {k: v.shape[1] for k, v in sim.observe().items()} == robot.senses


def test_a_drone_without_motors_in_the_file_gets_rotors(take):
    _found, robot = take(copter())
    assert robot.kind == "rotors" and len(robot.motors) == 4 and not robot.joints
    sim = drive(robot, [0.0] * 4)
    assert sim.status().height == pytest.approx(robot.standing_height, abs=0.02)
    assert abs(sim.data.qvel[5]) < 0.01  # they don't make it spin
    assert drive(robot, [0.3] * 4, 0.5).status().height > robot.standing_height + 0.01


MJLAB = pytest.importorskip("mjlab").__path__[0]


def from_disk(robot):
    folder = Path(MJLAB) / "asset_zoo/robots" / robot / "xmls"
    return {
        f.relative_to(folder).as_posix(): f.read_bytes() for f in folder.rglob("*") if f.is_file()
    }


def test_a_real_dog_from_a_mujoco_file(take):
    found, robot = take(from_disk("unitree_go1"))
    assert robot.kind == "legs" and len(robot.motors) == 12 and len(robot.feet) == 4
    assert 0.2 < robot.standing_height < 0.4
    assert "stands by itself" in said(found)


def test_parts_get_names_that_say_what_they_are(take):
    _, robot = take(from_disk("unitree_g1"))
    assert set(robot.limbs) == {"left leg", "right leg", "waist", "left arm", "right arm"}


def test_a_real_humanoid(take):
    _found, robot = take(from_disk("unitree_g1"))
    assert robot.kind == "legs" and len(robot.motors) == 29 and len(robot.feet) == 2
    assert 0.6 < robot.standing_height < 0.9
    sim = Simulation(robot.id, RestBrain(29))
    sim.step()
    assert not sim.ground_contact().other  # every part of its soles may touch the floor


def test_an_arm_comes_loose_with_a_warning(take):
    found, robot = take(from_disk("i2rt_yam"))
    assert robot.motors
    assert "bolted" in said(found, "warn")


# What you can change


def test_you_can_say_what_it_is_and_where_its_front_is(take):
    found, robot = take(cart(), name="Digger", front=180)
    assert found["id"] == "digger" and robot.name == "Digger"
    assert drive(robot, [1.0, 1.0]).body_velocity()[0] > 0.2  # ahead is now the other way
    ball = robot.build_spec().compile()
    casters = [g for g in range(ball.ngeom) if ball.geom_size[g][0] == pytest.approx(0.02)]
    assert ball.geom_pos[casters[0]][0] == pytest.approx(0.09)

    found, robot = take(cart(), kind="legs")
    assert robot.kind == "legs"


def test_stronger_motors_can_do_more(take):
    def strength(robot):
        return abs(robot.build_spec().compile().actuator_forcerange[0, 1])

    _, normal = take(crawler())
    weak = strength(normal)
    _, strong = take(crawler(), strength=2.0, replace=normal.id)
    assert strong.id == normal.id and strength(strong) == pytest.approx(2 * weak)


def test_the_same_name_twice_makes_two_machines(take):
    first, _ = take(cart())
    second, _ = take(cart())
    assert (first["id"], second["id"]) == ("my-cart", "my-cart-2")


# Shapes


def with_mesh(path, scale=""):
    return cart(wheel='<cylinder radius="0.05" length="0.02"/>').replace(
        b'<box size="0.24 0.16 0.06"/>', f'<mesh filename="{path}" {scale}/>'.encode()
    )


@pytest.mark.parametrize("text", [False, True])
def test_shapes_are_found_wherever_the_file_says_they_are(take, text):
    files = {
        "my_robot/urdf/robot.urdf": with_mesh("package://my_robot/meshes/Body.STL"),
        "my_robot/meshes/body.stl": cube(0.1, text),
        "my_robot/other/body.stl": b"not this one",
    }
    _, robot = take(files)
    model = robot.build_spec().compile()
    assert model.nmesh == 1
    assert np.ptp(model.mesh_vert, axis=0) == pytest.approx([0.1] * 3, abs=1e-3)


def test_collada_shapes_keep_their_size_and_colour(take):
    _, robot = take({"r.urdf": with_mesh("meshes/a.dae"), "meshes/a.dae": DAE.encode()})
    model = robot.build_spec().compile()
    seen = [g for g in range(model.ngeom) if model.geom_group[g] < 3 and model.geom_dataid[g] >= 0]
    assert model.geom_rgba[seen[0]].tolist() == pytest.approx([1, 0.5, 0, 1])
    assert np.ptp(model.mesh_vert, axis=0).max() == pytest.approx(0.1414, abs=0.01)


def test_very_detailed_shapes_are_made_lighter(take):
    n = 340  # squares each way, so about 230,000 triangles
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, np.pi, n + 1))
    p = 0.1 * np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)], -1)
    a, b, c, d = p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]
    faces = np.concatenate([np.stack([a, b, c], 2), np.stack([a, c, d], 2)]).reshape(-1, 9)
    rows = np.zeros(len(faces), np.dtype([("n", "<f4", 3), ("v", "<f4", 9), ("a", "<u2")]))
    rows["v"] = faces
    ball = b"\0" * 80 + struct.pack("<I", len(rows)) + rows.tobytes()
    found, robot = take({"r.urdf": with_mesh("ball.stl"), "ball.stl": ball})
    model = robot.build_spec().compile()
    assert 1000 < model.nmeshface <= 30_000
    assert np.ptp(model.mesh_vert, axis=0) == pytest.approx([0.2] * 3, abs=0.01)
    assert "detail" in said(found)
    size = sum(f.stat().st_size for f in robot.folder.rglob("*") if f.is_file())
    assert size < 2_000_000


# What can go wrong


def zipped(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return out.getvalue()


def test_a_zip_is_opened(take):
    files = unpack({"robot.zip": zipped({"a/r.urdf": cart(), "a/README.md": b"hi"})})
    assert set(files) == {"a/r.urdf"}
    assert take(files)[1].kind == "wheels"


@pytest.mark.parametrize(
    "path", ["../../evil.urdf", "C:/evil.urdf", "/evil.urdf", "a\\..\\..\\e.urdf"]
)
def test_a_zip_cannot_point_outside_itself(path):
    files = unpack({"robot.zip": zipped({path: cart(), "ok.urdf": cart()})})
    assert all(".." not in f and ":" not in f and not f.startswith("/") for f in files)


def test_a_zip_that_unfolds_into_far_too_much_is_refused(monkeypatch):
    monkeypatch.setattr("robotlab.importer.MOST_BYTES", 1_000_000)
    with pytest.raises(ImportProblem, match="too big"):
        unpack({"bomb.zip": zipped({"a.stl": b"\0" * 5_000_000})})


def test_a_file_can_only_use_what_came_with_it(take, tmp_path):
    secret = tmp_path / "secret.stl"
    secret.write_bytes(cube())
    model = f'<mujoco><asset><mesh name="m" file="{secret.as_posix()}"/></asset><worldbody><body><freejoint/><geom type="mesh" mesh="m"/></body></worldbody></mujoco>'
    with pytest.raises(ImportProblem, match="secret.stl"):
        take({"r.xml": model.encode()})


BALL_JOINT = b'<mujoco><worldbody><body name="b"><freejoint/><geom size=".1"/><body name="c"><joint name="hip" type="ball"/><geom size=".1" pos="0 0 -.3"/></body></body></worldbody></mujoco>'


@pytest.mark.parametrize(
    ("files", "says"),
    [
        ({"r.urdf": with_mesh("meshes/hull.stl")}, "hull.stl"),
        ({"r.urdf.xacro": b"<robot/>"}, "xacro"),
        ({"r.sdf": b"<sdf/>"}, "SDF"),
        ({"part.step": b"x"}, "drawing"),
        ({"notes.txt": b"x"}, "URDF"),
        ({"r.urdf": b"<robot name='x'><link"}, "can't be read"),
        ({"r.urdf": urdf(link("rock", '<sphere radius="0.1"/>', 1))}, "joint"),
        ({"r.xml": BALL_JOINT}, "hip"),
        ({"data.xml": b"<note>hello</note>"}, "URDF"),
    ],
)
def test_problems_are_explained(take, files, says):
    with pytest.raises(ImportProblem, match=says):
        take(files)


def test_nothing_is_left_behind_when_it_fails(take, tmp_path):
    with pytest.raises(ImportProblem):
        take({"r.xml": BALL_JOINT})
    assert not list(tmp_path.iterdir())


def test_the_robot_is_picked_over_the_scene_around_it(take):
    files = from_disk("unitree_go1")
    scene = b'<mujoco><include file="go1.xml"/><worldbody><light pos="0 0 3"/><geom type="plane" size="0 0 1"/></worldbody></mujoco>'
    found, robot = take(files | {"scene.xml": scene})
    assert found["model"] == "go1.xml" and "scene.xml" in found["models"]
    found, robot = take(files | {"scene.xml": scene}, model="scene.xml")
    assert len(robot.motors) == 12  # and the floor and the lamp stay behind


def test_a_slow_machine_is_tested_at_a_speed_it_can_reach(take):
    from robotlab.evaluate import MOVE, suite_for

    _, robot = take(cart())
    assert suite_for(robot.id) == MOVE  # fast enough for the usual test
    file = robot.folder / "machine.toml"
    text = file.read_text("utf8")
    limits = next(x for x in text.splitlines() if x.startswith("limits"))
    file.write_text(text.replace(limits, "limits = [0.3, 0.0, 1.0]"), "utf8")
    slow = suite_for(robot.id)
    assert slow.name == "move-0.2@1" and slow.command == (0.2, 0.0, 0.0)
    assert slow.tolerance == pytest.approx(0.06)
