# Lab guide: settings, Python, plugins and studies

This is the guide for people who want every number. The app's **Lab** screen, the command line and Python all use the same
engine and the same files, so you can start in one and finish in another.

Everything here is simulation. A result may not transfer to a real robot.

First open a terminal in the project folder. This makes the `robotlab` command available until you close the terminal:

```powershell
$env:Path = "$env:USERPROFILE\.robotlab\venv\Scripts;$env:Path"
```

If the environment doesn't exist yet, run `.\start.cmd` once. `robotlab doctor` checks that your computer can train.

## Example: your own reward, five seeds, one plot

**1. Write the reward.** A reward gives points during practice. Save this as `rewards/stay low.py`, or write it in the app
under **Lab**, then **Rewards**.

```python
import torch

WEIGHT = -2.0  # below 0 makes it a penalty


def reward(world):
    height = world.body_position[:, 2]
    return torch.clamp(height - 0.28, min=0)  # metres above 28 cm, one number per robot
```

**2. Describe the study.** Save this as `configs/low.toml`. Settings in `[base]` are shared, and each method changes some.

```toml
name = "low"
seeds = [0, 1, 2, 3, 4]

[base]
robot = "unitree_go1"
steps = 15_000_000
rhythm = 3.0

[methods.standard]

[methods.low]
rewards = ["stay level"]    # use "stay low" once you have saved it
```

**3. Run it without a browser.** Ten brains take about an hour on an RTX 4050 laptop. If it stops for any reason, the same
command carries on where it was.

```powershell
robotlab study configs/low.toml
```

**4. Compare and plot.** The command prints a table of means with 95% confidence intervals and saves it in
`runs/studies/low/summary.md`. The curves can be saved as SVG, PDF or PNG:

```powershell
robotlab plot runs/studies/low --out low.svg
```

## Settings of one run

`robotlab train FILE` needs a TOML file like this one. The **New run** tab in the app takes the same settings as JSON.

```toml
name = "careful"
robot = "unitree_go1"        # or "drone", "rover", or your own machine
seed = 0
robots = 4096                # copies practising at once. Lower this first if memory runs out
steps = 30_000_000           # decisions made by all of them together
save_every = 25              # rounds of practice between saved brains

rhythm = 3.0                 # an extra sense: a clock, in ticks a second. 0 is none
memory = 0                   # past moments it can still feel, up to 10
real_senses = false          # true leaves out body speed, which a real robot can't feel directly
sensors = ["radar"]          # files in sensors/
rewards = ["stay level"]     # files in rewards/
instinct = "Trot.json"       # makes a hybrid
correction = 0.5             # how strongly the network's corrections count
injury = "any"               # one limb is limp in each copy. Or name one, such as "front left"
start_from = ""              # a finished run in the same folder to train further

[goals]                      # the sliders in the app
obey = 1
smooth = 1
high_steps = 1
pushes = 1

[expert]                     # any number inside the task or the learning method
"ppo.algorithm.gamma" = 0.98
```

`robotlab parameters` lists every name you can use under `[expert]`, with its standard value. It covers the PPO settings, network
size, reward weights, random shoves and random physics. Physics and the 50 decisions a second aren't in the list, because practice
must use the same physics as watching and testing. An unknown name or a wrong type is refused before training starts.

A world is a table with obstacles, or the name of one saved in the app: `world = "my world"`.

## Commands

| Command | What it does |
|---|---|
| `robotlab train FILE [--seed N] [--steps N]` | Trains one brain |
| `robotlab resume RUN` | Continues a run that was paused or cut off |
| `robotlab rerun RUN` | Trains again with the settings of an earlier run |
| `robotlab study FILE` | Trains and compares several methods over several seeds |
| `robotlab eval BRAIN [--video walk.mp4]` | The fixed movement test |
| `robotlab torture BRAIN` | The fixed torture test |
| `robotlab plot PATHS --out FILE [--metric NAME]` | Learning curves |
| `robotlab deploy BRAIN` | A pack for a real robot |
| `robotlab parameters [--robot NAME]` | Every expert setting |
| `robotlab serve`, `robotlab doctor` | The app, and a check of this computer |

## Python

`robotlab.api` holds everything meant for your own scripts.

```python
import robotlab.api as rl

if __name__ == "__main__":  # needed on Windows, because training starts new Python programs
    run = rl.train(rl.TrainConfig(name="careful", rhythm=3.0, steps=20_000_000))
    brain = rl.open_brain(run / "brain.pt", "unitree_go1")
    print(rl.evaluate(brain, "unitree_go1").summary())
    print(rl.torture(brain, "unitree_go1")["score"])
    rl.deploy(run / "brain.pt", "unitree_go1", "careful.zip")
```

You can also step the simulation yourself:

```python
import robotlab.api as rl

brain = rl.open_brain("src/robotlab/robots/go1/brains/walker.pt", "unitree_go1")
sim = rl.Simulation("unitree_go1", brain, rl.World((rl.Object("box", 2.0, 0.0),)))
sim.command = (0.5, 0.0, 0.0)  # forward, left and turning speed
for step in range(500):  # 10 seconds
    if step == 200:
        sim.shove(1.0)  # sideways, in metres a second
    sim.step()
print(sim.status())
```

`Simulation` also has `set_grip`, `set_strength`, `set_slope`, `set_load` and `heal`.

## Plugins

A plugin is a file you add. Yours go in folders in the project, and one with the same name as an example replaces it.

| Plugin | Where | Working example |
|---|---|---|
| Sensor | `sensors/name.py` | `src/robotlab/examples/sensors/radar.py` |
| Reward | `rewards/name.py` | `src/robotlab/examples/rewards/stay level.py` |
| Brain or instinct | `brains/name.json`, made in Build | `configs/Trot.json` |
| World | `worlds/name.json`, made in World | the ready-made worlds in the app |
| Machine | `machines/name/` | `src/robotlab/robots/rover/` |

Injuries and learning methods can't be added as files. You can choose which limb is limp and change every PPO setting, but another
injury or algorithm means editing `simulation.py` and `labenv.py`, or `train.py`.

**Sensors and rewards are ordinary Python with full access to your computer.** They run in a separate process with a time limit,
which stops accidents. It is not a secure sandbox. Read other people's files before you use them.

### What `world` contains

Every value has one row per robot. Work on all rows at once with PyTorch, and use `torch.where` instead of `if`.

| Name | Shape | Meaning |
|---|---|---|
| `body_position` | [N, 3] | metres from its start. The third number is height |
| `body_velocity`, `body_rotation` | [N, 3] | speed and turning speed, as the body feels them |
| `gravity` | [N, 3] | which way is down, as the body feels it. Upright is (0, 0, -1) |
| `joint_positions`, `joint_speeds` | [N, joints] | radians away from the resting pose, and radians a second |
| `feet_down` | [N, feet] | 1 when touching the ground |
| `distances` | [N, 16] | metres to the nearest thing in 16 directions, 4 at most |
| `command`, `action` | [N, 3], [N, motors] | rewards only: what was asked, and what the brain just did |

A sensor returns a few numbers for each robot:

```python
import torch

NAMES = ["lean forward", "lean left"]


def read(world):
    return world.gravity[:, :2]
```

### Your own machine

A machine is a folder in `machines/` with a MuJoCo XML model and a `machine.toml`. Copy the rover's folder and change it. No code
in the folder is run.

```toml
name = "My robot"
kind = "legs"                  # legs, wheels or rotors
model = "my-robot.xml"
body = "body"                  # its first body, which needs a free joint
height = 0.3                   # metres, when it stands

[rest_pose]
hip = 0.4

[motors]
order = ["hip"]                # the joint or site of each motor in the model
offset = "rest_pose"           # what a motor does when the brain says 0. Also a number, or "hover"
scale = 0.25                   # how much 1.0 from the brain adds

[ground]                       # parts that should touch the floor
"front foot" = "foot_shape"

[limbs]                        # groups that can be broken together
"front leg" = ["hip"]

[steering]
limits = [1.0, 0.5, 1.0]       # fastest forward, sideways and turning
```

MuJoCo simulates rigid parts, joints and simple thrust. It doesn't model wings, water, soft bodies or cloth. The standard rewards suit
machines that move where they're told. An arm that picks things up would need its own task.

## What every run saves

A run folder has the full settings (`config.json`, `task.json`), the seed, code version, package versions and hardware
(`manifest.json`), raw numbers (`metrics.jsonl`), the movement test of every saved brain (`tests.jsonl`) and the brains themselves.
The app exports the numbers as CSV.

**The same settings don't give exactly the same brain.** Graphics cards add numbers in a different order each time, and tiny
differences grow. Expect similar results, and use several seeds. One seed is only exploratory.

Tests have names with versions, such as `walk-flat@1`. A changed test gets a new version, so old scores are never compared with it.

## Real robots

`robotlab deploy BRAIN` makes a zip with the network (ONNX and plain NumPy), every number needed to use it, a controller with safety
stops, the training data and instructions. Before you get it, the controller has to drive the simulated machine through the same
interface you'll fill in. None of these packs has been tried on a real robot. The README in the pack starts with safety.

Set `real_senses = true` when you train a brain for a real robot.
