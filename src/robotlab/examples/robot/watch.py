"""Watch the brain move the robot, in MuJoCo's own viewer.

    pip install -r requirements.txt
    python watch.py                       a window. Drag to look around, close it to stop
    python watch.py --forward 0.8         ask for another speed
    python watch.py --no-window           only print how fast it goes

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
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)

    def measure(self) -> dict:
        """What the robot feels. A real one reads these from its sensors."""
        d = self.data
        axes = d.xmat[self.body].reshape(
            3, 3
        )  # columns: where the body's front, left and top point
        touching = set(d.contact.geom.ravel().tolist())
        return {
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

    def move(self, commands: np.ndarray) -> None:
        self.data.ctrl[:] = commands[self.about["motor_order"]]
        mujoco.mj_step(self.model, self.data, PHYSICS_STEPS)
        mujoco.mj_forward(self.model, self.data)

    def tilt(self) -> float:
        return math.degrees(math.acos(np.clip(self.data.xmat[self.body][8], -1, 1)))


def walk(command, seconds: float, folder: Path = HERE, window=None) -> tuple[float, bool]:
    """Returns the average forward speed in m/s, and whether it stayed up."""
    brain = Brain(folder)
    robot = Robot(brain)
    viewer = window(robot.model, robot.data) if window else None
    speeds, due = [], time.monotonic()
    while len(speeds) < seconds / 0.02 and (viewer is None or viewer.is_running()):
        felt = robot.measure()
        robot.move(brain.decide(felt, command))
        speeds.append(felt["body_velocity"][0])
        if robot.tilt() > 70:
            break
        if viewer:
            viewer.cam.lookat[:] = robot.data.xpos[robot.body]
            viewer.sync()
            due += 0.02
            time.sleep(max(0.0, due - time.monotonic()))
    if viewer:
        viewer.close()
    return float(np.mean(speeds[50:] or [0.0])), robot.tilt() <= 70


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
    length = a.seconds or (10 if a.no_window else math.inf)
    speed, up = walk((a.forward, a.left, a.turn), length, window=open_window)
    print(
        f"Average speed {speed:.2f} m/s, asked for {a.forward:.2f}. {'It stayed up.' if up else 'It fell over.'}"
    )
