"""Run this brain on a real machine. Needs Python and numpy. Read README.md before you power anything.

1. Fill in the class MyRobot with your machine's own library.
2. Try it with the machine hanging in the air or on a stand:  python run_on_robot.py --dry-run
3. Only then:  python run_on_robot.py --forward 0.2 --seconds 5
"""

import argparse
import math
import time

import numpy as np
from brain import Brain, Stopped


class MyRobot:
    """The link to your hardware. Every list is in the order given in deploy.json."""

    def read(self) -> dict:
        """The newest measurements, as plain lists or numpy arrays:

        gravity          3 numbers, which way is down as the body feels it. Upright is (0, 0, -1)
        body_rotation    3 numbers, turning speed in rad/s: roll, pitch, yaw
        joint_positions  radians, measured from the model's own zero, not from the resting pose
        joint_speeds     radians a second
        body_velocity    m/s forward, left, up. Only if deploy.json lists it, and you can estimate it
        height           metres above the ground. Only for machines that fly
        flag             2 numbers, how many metres ahead and to the left the flag is. Only for a brain that goes to one
        distances        16 numbers, metres to the nearest thing all around, 4 at most. The first is ahead, then
                         anticlockwise. Only if one of your sensors uses it
        age              seconds since these were measured
        """
        raise NotImplementedError("Fill in read() for your machine.")

    def send(self, commands: np.ndarray, strength: float) -> None:
        """Pass one command to each motor. deploy.json says what a command means, and how stiff to be.

        `strength` grows from 0 to 1 while starting. Multiply stiffness and damping by it.
        """
        raise NotImplementedError("Fill in send() for your machine.")

    def stop(self) -> None:
        """Make the machine safe: usually damping only, or motors off. Called however the program ends."""
        raise NotImplementedError("Fill in stop() for your machine.")

    def stop_pressed(self) -> bool:
        """True if someone pressed your stop button. You must have one that works without this program too."""
        raise NotImplementedError("Fill in stop_pressed() for your machine.")


def check(measured: dict, most_tilt: float, oldest: float) -> None:
    """Refuse to go on if the machine is tipping over, or the measurements can't be trusted."""
    for name, value in measured.items():
        if not np.isfinite(np.asarray(value, dtype=float)).all():
            raise Stopped(f"The measurement {name} isn't a finite number.")
    if measured.get("age", 0) > oldest:
        raise Stopped(f"The newest measurements are {measured['age']:.2f} s old.")
    down = np.asarray(measured["gravity"], dtype=float)
    tilt = math.degrees(math.acos(float(np.clip(-down[2] / np.linalg.norm(down), -1, 1))))
    if tilt > most_tilt:
        raise Stopped(f"It leans {tilt:.0f} degrees, more than {most_tilt:.0f}.")


def run(robot, brain: Brain, command, seconds: float, clock=time, height: float = 1.0) -> str:
    """Start gently, then follow `command` (forward m/s, left m/s, turning rad/s). Returns why it ended."""
    safe, step = brain.about["safety"], brain.about["seconds_per_decision"]
    command = np.clip(command, -np.array(safe["command_limits"]), safe["command_limits"])
    late = 0
    try:
        brain.reset()
        warm_up = 0.0 if brain.about["kind"] == "rotors" else safe["start_seconds"]
        for i in range(round(warm_up / step)):  # move slowly to the resting pose. Hold it up
            check(robot.read(), safe["most_tilt"], safe["oldest_measurement"])
            if robot.stop_pressed():
                return "The stop button was pressed."
            robot.send(np.clip(brain.offset, brain.low, brain.high), (i + 1) * step / warm_up)
            clock.sleep(step)
        due = clock.monotonic()
        for i in range(round(seconds / step)):
            if robot.stop_pressed():
                return "The stop button was pressed."
            measured = robot.read()
            check(measured, safe["most_tilt"], safe["oldest_measurement"])
            goal = brain.about["flag"]
            if goal and math.hypot(*measured["flag"]) < goal["reached"]:
                return "It reached the flag."
            ease = min(1.0, (i + 1) * step / safe["speed_up_seconds"])
            robot.send(brain.decide(measured, command * ease, height), 1.0)
            due += step
            wait = due - clock.monotonic()
            late = late + 1 if wait < -step else 0
            if late >= 5:
                raise Stopped("This computer can't keep up with 50 decisions a second.")
            if wait > 0:
                clock.sleep(wait)
        return "Finished."
    except Stopped as e:
        return f"Stopped for safety: {e}"
    finally:
        robot.stop()


class DryRun(MyRobot):
    """Reads your machine, but only prints what it would send."""

    def __init__(self, robot: MyRobot):
        self.robot, self.read, self.stop_pressed, self.count = (
            robot,
            robot.read,
            robot.stop_pressed,
            0,
        )

    def send(self, commands: np.ndarray, strength: float) -> None:
        self.count += 1
        if self.count % 25 == 1:
            print(f"strength {strength:.2f}, commands {np.round(commands, 2).tolist()}")

    def stop(self) -> None:
        print("Dry run over. Nothing was sent.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--forward", type=float, default=0.0)
    p.add_argument("--left", type=float, default=0.0)
    p.add_argument("--turn", type=float, default=0.0)
    p.add_argument("--height", type=float, default=1.0, help="only for machines that fly")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    machine = MyRobot()
    if a.dry_run:
        machine = DryRun(machine)
    print(run(machine, Brain(), (a.forward, a.left, a.turn), a.seconds, height=a.height))
