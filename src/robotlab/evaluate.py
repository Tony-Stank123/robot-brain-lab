"""Fixed, versioned tests for a brain, on the same physics you watch.

Never edit a published suite. Add a new version (walk-flat@2) so old scores stay comparable.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from .brains import Brain
from .flag import REACHED, course_for
from .robots import load_robot
from .simulation import Simulation, Start
from .worlds import World


@dataclass(frozen=True)
class Suite:
    name: str
    command: tuple[float, float, float]  # forward m/s, sideways m/s, turning rad/s
    seconds: float
    trials: int
    needed: int
    tolerance: float  # m/s
    seed: int
    # Signs of cheating, averaged over all trials
    min_lifts_per_second: float = 1.0
    max_body_contact_share: float = 0.02
    max_foot_slip: float = 0.15  # m/s
    min_height: float = 0.20  # m. Standing is 0.29

    def passes(self, t: "Trial") -> bool:
        return not t.fell and abs(t.speed - self.command[0]) <= self.tolerance


WALK_FLAT = Suite("walk-flat@1", (0.5, 0.0, 0.0), 10.0, trials=10, needed=9, tolerance=0.15, seed=1)
# For machines without feet, there is nothing to say about steps. Did it go where it was told?
MOVE = Suite(
    "move@1",
    (0.5, 0.0, 0.0),
    10.0,
    trials=10,
    needed=9,
    tolerance=0.15,
    seed=1,
    min_lifts_per_second=0,
    max_foot_slip=math.inf,
    min_height=0,
)
SUITES = {s.name: s for s in (WALK_FLAT, MOVE)}


def suite_for(robot: str) -> Suite:
    machine = load_robot(robot)
    if machine.id == "unitree_go1":
        return WALK_FLAT
    fastest = machine.steer_limits[0]
    if fastest >= MOVE.command[0]:
        return MOVE
    speed = round(
        max(0.01, 0.7 * fastest), 1 if fastest > 0.2 else 2
    )  # too slow for the usual test
    return replace(MOVE, name=f"move-{speed}@1", command=(speed, 0.0, 0.0), tolerance=0.3 * speed)


@dataclass(frozen=True)
class Trial:
    trial: int
    fell: bool
    seconds: float
    speed: float  # average forward speed as the robot sees it, m/s
    sideways: float  # average sideways speed, m/s
    distance: float  # straight line from start to finish, m
    height: float  # average height of the body, m
    work_per_metre: float  # joules of motor work per metre walked
    lifts_per_second: tuple[float, ...]  # steps per second, for each foot
    body_contact_share: float  # share of the time anything but a foot touches the ground
    foot_slip: float  # average speed of feet that are on the ground, m/s


@dataclass(frozen=True)
class Report:
    suite: Suite
    trials: tuple[Trial, ...]
    feet: tuple[str, ...] = ("front right", "front left", "rear right", "rear left")

    @property
    def successes(self) -> int:
        return sum(self.suite.passes(t) for t in self.trials)

    @property
    def follows_command(self) -> bool:
        return self.successes >= self.suite.needed

    @property
    def problems(self) -> list[str]:
        """Signs that it moves without really walking."""
        s, found = self.suite, []
        for foot, rate in zip(
            self.feet, np.mean([t.lifts_per_second for t in self.trials], axis=0), strict=True
        ):
            if rate < s.min_lifts_per_second:
                found.append(f"The {foot} foot hardly steps ({rate:.1f} per second).")
        if (
            share := np.mean([t.body_contact_share for t in self.trials])
        ) > s.max_body_contact_share:
            found.append(f"Its body or legs touch the ground {share:.0%} of the time.")
        if (slip := np.mean([t.foot_slip for t in self.trials])) > s.max_foot_slip:
            found.append(f"Its feet slid along the ground at {slip:.2f} m/s.")
        if (height := np.mean([t.height for t in self.trials])) < s.min_height:
            found.append(f"It crouches: the body is only {height * 100:.0f} cm high.")
        return found

    @property
    def passed(self) -> bool:
        return self.follows_command and not self.problems


def start_for(suite: Suite, trial: int, joints: int) -> Start:
    """A slightly different start for each trial, and always the same one for that trial."""
    rng = np.random.default_rng([suite.seed, trial])
    return Start(
        yaw=rng.uniform(-math.pi, math.pi),
        joint_offsets=rng.uniform(-0.1, 0.1, joints),
        lift=rng.uniform(0.01, 0.04),
        velocity=tuple(rng.uniform(-0.2, 0.2, 2)),
    )


def run_trial(
    sim: Simulation, suite: Suite, trial: int, on_step: Callable[[Simulation], None] | None = None
) -> Trial:
    sim.reset(start_for(suite, trial, len(sim.robot.joints)))
    sim.command = suite.command
    dt, start = sim.decision_seconds, sim.data.xpos[sim.trunk, :2].copy()
    speeds, heights, slips, down, body_contacts, work, fell = [], [], [], [], [], 0.0, False
    for _ in range(round(suite.seconds / dt)):
        sim.step()
        contact = sim.ground_contact()
        fell = sim.status().fallen or contact.trunk
        speeds.append(sim.body_velocity()[:2])
        heights.append(sim.data.xpos[sim.trunk, 2])
        down.append(contact.feet)
        body_contacts.append(contact.other)
        slips += list(sim.foot_speeds()[list(contact.feet)])
        work += sim.motor_power() * dt
        if on_step:
            on_step(sim)
        if fell:
            break
    seconds = len(speeds) * dt
    forward, sideways = np.mean(speeds, axis=0)
    walked = abs(forward) * seconds
    return Trial(
        trial=trial,
        fell=bool(fell),
        seconds=seconds,
        speed=float(forward),
        sideways=float(sideways),
        distance=float(np.linalg.norm(sim.data.xpos[sim.trunk, :2] - start)),
        height=float(np.mean(heights)),
        work_per_metre=float(work / walked) if walked > 0.1 else math.inf,
        lifts_per_second=tuple(n / seconds for n in _count_steps(np.array(down))),
        body_contact_share=float(np.mean(body_contacts)),
        foot_slip=float(np.mean(slips)) if slips else 0.0,
    )


def _count_steps(down: np.ndarray) -> list[int]:
    """Landings after at least 0.06 s in the air, so contact flicker doesn't count as a step."""
    steps = []
    for foot in down.T:
        count = air = 0
        for on_ground in foot:
            if on_ground:
                count += air >= 3
                air = 0
            else:
                air += 1
        steps.append(count)
    return steps


FLAG_SUITE = "reach-flag@1"


@dataclass(frozen=True)
class FlagTrial:
    trial: int
    reached: bool
    fell: bool
    seconds: float  # until it arrived, fell or ran out of time


@dataclass(frozen=True)
class FlagReport:
    trials: tuple[FlagTrial, ...]
    allowed: float  # seconds
    suite: str = FLAG_SUITE

    @property
    def successes(self) -> int:
        return sum(t.reached for t in self.trials)

    @property
    def passed(self) -> bool:
        return self.successes >= 0.9 * len(self.trials)

    @property
    def seconds(self) -> float | None:
        """How long the tries that got there took, on average."""
        found = [t.seconds for t in self.trials if t.reached]
        return float(np.mean(found)) if found else None


def flag_ended(sim: Simulation, allowed: float) -> str:
    """Has this try ended? "reached", "fell", "slow", or nothing yet."""
    if np.linalg.norm(sim.to_flag()) < REACHED:
        return "reached"
    if sim.status().fallen:
        return "fell"
    return "slow" if sim.data.time >= allowed - 1e-9 else ""


def evaluate_flag(brain: Brain, robot: str, world: World, trials: int = 10) -> FlagReport:
    """Start at the usual place, facing any way, and see whether it reaches the flag in time."""
    sim, allowed = Simulation(robot, brain, world), course_for(world, robot).seconds
    found = []
    for i in range(trials):
        sim.reset(start_for(WALK_FLAT, i, len(sim.robot.joints)))
        while not (end := flag_ended(sim, allowed)):
            sim.step()
        found.append(FlagTrial(i, end == "reached", end == "fell", float(sim.data.time)))
    return FlagReport(tuple(found), allowed)


def evaluate(brain: Brain, robot: str, suite: Suite | None = None) -> Report:
    suite = suite or suite_for(robot)
    sim = Simulation(robot, brain)
    trials = tuple(run_trial(sim, suite, i) for i in range(suite.trials))
    return Report(suite, trials, sim.robot.foot_names)
