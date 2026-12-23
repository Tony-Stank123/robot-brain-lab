"""Watch the brain move the robot, in MuJoCo's own viewer.

    pip install -r requirements.txt
    python watch.py                       a window. Drag to look around, close it to stop
    python watch.py --forward 0.8         ask for another speed
    python watch.py --no-window           only print how fast it goes

A brain that goes to a flag finds its own way, so --forward does nothing. A new flag appears when it gets there.

This is the loop inside every robot: measure, decide, move the motors. It runs 50 times a second.
"""

import argparse
import math
import time
from pathlib import Path

import mujoco
import numpy as np
from brain import Brain

HERE = Path(__file__).parent
PHYSICS_STEPS = 4  # of 0.005 seconds, between two decisions


class Robot:
    def __init__(self, brain: Brain):
        self.about = brain.about
        self.model = mujoco.MjModel.from_xml_path(str(HERE / "robot" / "robot.xml"))
        self.data = mujoco.MjData(self.model)
        self.body = self.model.body("robot/" + self.about["body"]).id
        joints = [self.model.joint("robot/" + j["name"]) for j in self.about["joints"]]
        self.angles = [j.qposadr[0] for j in joints]
        self.speeds = [j.dofadr[0] for j in joints]
        self.feet = [self.model.geom("robot/" + g).id for g in self.about["feet"]]
        goal = self.about["flag"]
        self.flag = np.array(goal["place"]) if goal else None
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)

    def measure(self) -> dict:
        """What the robot feels. A real one reads these from its sensors."""
        d = self.data
        axes = d.xmat[self.body].reshape(
            3, 3
        )  # columns: where the body's front, left and top point
        touching = set(d.contact.geom.ravel().tolist())
        felt = {
            "gravity": -axes[2],
            "body_rotation": d.sensor("robot/imu_ang_vel").data.copy(),
            "body_velocity": d.sensor("robot/imu_lin_vel").data.copy(),
            "body_position": d.xpos[self.body].copy(),
            "joint_positions": d.qpos[self.angles].copy(),
            "joint_speeds": d.qvel[self.speeds].copy(),
            "height": float(d.xpos[self.body, 2]),
            "feet_down": np.array([float(f in touching) for f in self.feet]),
            "distances": np.full(16, 4.0),  # nothing around: this world is an empty floor
        }
        if self.flag is not None:  # how far ahead and to the left it is, seen from the body
            x, y = self.flag - d.xpos[self.body][:2]
            facing = math.atan2(axes[1, 0], axes[0, 0])
            c, s = math.cos(facing), math.sin(facing)
            felt["flag"] = np.array([c * x + s * y, c * y - s * x])
        return felt

    def move(self, commands: np.ndarray) -> None:
        self.data.ctrl[:] = commands[self.about["motor_order"]]
        mujoco.mj_step(self.model, self.data, PHYSICS_STEPS)
        mujoco.mj_forward(self.model, self.data)

    def tilt(self) -> float:
        return math.degrees(math.acos(np.clip(self.data.xmat[self.body][8], -1, 1)))


def show_flag(viewer, place) -> None:
    pole = viewer.user_scn.geoms[0]
    shape, size, at = mujoco.mjtGeom.mjGEOM_CYLINDER, [0.03, 0.03, 0.4], [*place, 0.4]
    mujoco.mjv_initGeom(pole, shape, size, at, np.eye(3).ravel(), np.array([1, 0.45, 0.1, 1]))
    viewer.user_scn.ngeom = 1


def walk(
    command, seconds: float, folder: Path = HERE, window=None
) -> tuple[float, bool, float | None]:
    """Returns the average forward speed in m/s, whether it stayed up, and when it reached the flag, if it did."""
    brain = Brain(folder)
    robot = Robot(brain)
    viewer = window(robot.model, robot.data) if window else None
    speeds, due, reached, places = [], time.monotonic(), None, np.random.default_rng(0)
    if viewer and robot.flag is not None:
        show_flag(viewer, robot.flag)
    while len(speeds) < seconds / 0.02 and (viewer is None or viewer.is_running()):
        felt = robot.measure()
        robot.move(brain.decide(felt, command))
        speeds.append(felt["body_velocity"][0])
        if robot.tilt() > 70:
            break
        if "flag" in felt and math.hypot(*felt["flag"]) < brain.about["flag"]["reached"]:
            reached = reached or 0.02 * len(speeds)
            if not viewer:
                break
            around, far = places.uniform(-math.pi, math.pi), places.uniform(2, 5)
            robot.flag = robot.flag + far * np.array([math.cos(around), math.sin(around)])
            show_flag(viewer, robot.flag)
        if viewer:
            viewer.cam.lookat[:] = robot.data.xpos[robot.body]
            viewer.sync()
            due += 0.02
            time.sleep(max(0.0, due - time.monotonic()))
    if viewer:
        viewer.close()
    return float(np.mean(speeds[50:] or [0.0])), robot.tilt() <= 70, reached


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--forward", type=float, default=0.5, help="m/s")
    p.add_argument("--left", type=float, default=0.0, help="m/s")
    p.add_argument("--turn", type=float, default=0.0, help="rad/s")
    p.add_argument("--seconds", type=float)
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args()
    open_window = None
    if not a.no_window:
        from mujoco.viewer import launch_passive as open_window
    length = a.seconds or (20 if a.no_window else math.inf)
    speed, up, reached = walk((a.forward, a.left, a.turn), length, window=open_window)
    ending = "It stayed up." if up else "It fell over."
    if Brain().about["flag"]:
        print(
            f"It reached the flag in {reached:.1f} s." if reached else "It didn't reach the flag.",
            ending,
        )
    else:
        print(f"Average speed {speed:.2f} m/s, asked for {a.forward:.2f}. {ending}")
