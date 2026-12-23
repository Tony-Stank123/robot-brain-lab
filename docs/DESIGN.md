# Design: project format, Python API and plugins

Status: built. Sections 3, 5 and 6 were rewritten on 2026-12-23 to describe what exists instead of the first plan.

Read [PLAN.md](../PLAN.md) first. It explains the terms used here.

## 1. The brain interface

```python
class Brain(Protocol):
    def reset(self, env_ids: Tensor | None = None) -> None: ...
    def act(self, obs: Observation) -> Tensor: ...   # shape [N, 12]
```

- `N` is the number of robots. Playing uses `N = 1`; training uses hundreds or
  thousands. Every built-in brain uses the same code for both.
- `obs` is a dictionary of named senses, each shaped `[N, size]`.
- `reset(env_ids)` clears memory only for the robots that just restarted. A brain
  with a rhythm or a memory must never leak it between robots.
- An action is 12 numbers, one per motor, in a documented fixed order. `0` means
  "hold the standing pose". The number is an offset to the joint's target angle:
  `target = standing_pose + action_scale * action`.

### The four brain types

| Type | How `act` works | Trainable | ONNX export |
|---|---|---|---|
| Blocks | Block graph compiled to tensor operations | No | Yes, if every block supports it |
| Learning | Neural network | Yes | Yes |
| Code | User's Python, in a separate process | No | No |
| Hybrid | `clip(instinct + scale * correction)` | Yes (the correction only) | Only if the instinct supports it |

### Hybrid rules

- The network's last layer starts at zero, so an untrained hybrid behaves like
  its instinct before exploration noise is added.
- The network sees the same senses as a Learning brain, plus the instinct's
  current output. Without that, a hidden rhythm would make the world look random.
- The *combined* action is clipped. We log how often clipping happens, because
  constant clipping means the instinct and network are fighting.

### Code brains: two forms

**Playing** accepts ordinary Python for one robot:

```python
def act(obs, memory):
    action = [0.0] * 12
    if obs["roll"] > 0.1:
        ...
    return action
```

**Hybrid training** requires the vectorised template, because one ordinary Python
call per robot per step would leave the GPU idle:

```python
import torch

def init_memory(n, device):
    return {"phase": torch.zeros(n, device=device)}

def act(obs, memory):
    leaning = obs["roll"][:, 0] > 0.1            # one True/False per robot
    push = torch.where(leaning, 0.2, 0.0)        # use where() instead of if
    action = torch.zeros(obs["roll"].shape[0], 12, device=push.device)
    action[:, [1, 4]] = push[:, None]
    return action, memory
```

### Instinct validation (runs before any training)

1. Shape is `[N, 12]` for N = 1, 2 and 64.
2. No NaN or infinity on normal, extreme and random observations.
3. Robots do not affect each other: running a batch equals running each alone.
4. `reset` for robot 3 leaves robot 4's memory unchanged.
5. Actions stay in a sensible range. We report how often they needed clipping. Joint targets
   themselves aren't clipped to the joint range, because training doesn't do that either; the
   motors' torque limits are part of the physics.
6. Speed: the instinct must not take more than a set share of step time.

Failures name the block or line responsible.

## 2. The block compiler

```text
block graph (JSON) -> typed graph -> checks -> tensor program -> used to play AND train
                                         \--> readable Python ("Show me the code")
```

- Links are typed (number, true/false, per-leg, per-motor). Bad links are refused
  in the editor.
- Cycles are refused unless they pass through a memory block.
- One tensor program serves playing and training, so they cannot drift apart.
- A test runs the generated Python and the compiled program on the same inputs and
  requires equal outputs.
- **One way only.** Python does not convert back to blocks. The UI will say:
  "This makes a copy as code. Changes to the code won't change your blocks."

## 3. Files

The plan was one project folder with a `project.yaml`. What was built is simpler: small files that both views share.

| What | File |
|---|---|
| A block or code brain | `brains/name.json`: machine, blocks or code, and the sensors it uses. Export makes the same file |
| Settings of a run | TOML for people, saved in the run as `config.json` with every value filled in |
| A sensor or reward | `sensors/name.py`, `rewards/name.py` |
| A world | `worlds/name.json` |
| A study | TOML, with results in `runs/studies/name/` |

- Unknown fields are an error, because a typo in a reward name would otherwise ruin a run unnoticed.
- Files are written in one step (write a temporary file, then rename).
- A run copies the text of its sensors, rewards and instinct, so changing a file later can't change an old run.
- Importing a brain with Python in it shows a warning first.

## 4. Run record

Every run is automatically logged, from Explore too.

```text
runs/<date>_<name>_s<seed>/
  config.json            # our settings for this run
  task.json              # every task, reward and PPO value, no presets left
  manifest.json          # code commit + dirty flag, package versions, GPU, OS, physics hash
  metrics.jsonl          # raw metrics, one line per round of practice
  status.json            # running / stopped / done / failed + reason
  train.log              # everything the training libraries printed
  checkpoints/step_*.pt  # brains saved along the way, safe to open (no code inside)
  brain.pt               # the newest brain
  tests.jsonl            # the walking test for every saved brain, one line each
  brain.walk-flat@1.json # every trial of a test, written by `robotlab eval`
  resume.pt              # full training state, for `robotlab resume` and "Continue training"
```

JSON lines replaced Parquet in Phase 2: they need no extra package and survive a crash. Parquet
stays as an export format.

`robotlab rerun <run>` repeats it. GPU physics and training may add numbers in a
different order each time, so **we promise the same setup, not identical results.**

## 5. Python API and command line

See [LAB.md](LAB.md). `robotlab.api` holds the public functions, and the app and command line call the same ones.

Two parts of the plan were left out. There is no separate job queue: a study is a list of runs done one after another, and it
continues after a crash. There is no Parquet export, because CSV was enough and needs no extra package.

## 6. Plugins

See [LAB.md](LAB.md#plugins). Sensors, rewards, brains, worlds and machines are files. Injuries and learning algorithms aren't
plugins yet.

## 7. Live connection

- WebSocket `/ws/view`: binary body poses at up to 60 per second. If the browser
  falls behind, old frames are dropped rather than queued.
- The page also sends steering and brain choices over `/ws/view`.
- Training progress: the page asks `/api/runs/<id>` every 2 seconds. The answer comes from the run
  folder, so runs started from the command line appear too. A separate `/ws/metrics` wasn't needed.
- REST for everything else.
- **Localhost alone is not enough**: any website open in the same browser can try to
  reach a local port. The server binds to `127.0.0.1`, checks the `Host` and `Origin`
  headers, and requires a random token created at each start. Our own page receives it as a cookie.

## 8. Design for Phases 4 to 7 (2026-12-23)

Where this differs from sections 1 to 6, this section wins.

**Machines.** `Robot` becomes general. Motor command = `offset + scale * action`, whatever the motor does (hold an angle, spin
at a speed, push with a force). For legs the offset is the standing pose, for rotors it is the hover thrust. Zero action always
means "rest". Shipped machines: `unitree_go1`, `drone`, `rover`. Your own: a folder in `machines/` with `machine.toml` and a
MuJoCo XML file that defines its own motors.

**Worlds.** A world is a list of objects plus floor grip. Objects are added to the model after the machine, so the machine's
numbers never move. Fixed objects are part of the ground, movable ones have a free joint. Floor grip is changed live by giving
the floor priority over the feet.

**Injuries.** A strength from 0 to 1 for each motor scales its gains and its force limit. 0 is limp. The same function is used in
play, tests and training.

**Extra senses and hybrids live in one wrapper around the training environment.** After each step it appends extra senses
(rhythm clock, your own sensors, the instinct's output), and before each step it turns the network's output into
`clip(instinct + scale * correction)`. Play does the same in `Simulation.observe()`. So neither needs changes to mjlab.

**Your own sensors** get a `world` object with the same names in play and training: `body_position`, `body_velocity`,
`gravity`, `joint_positions`, `joint_speeds`, `feet_down`, `distances` (a fan of range-finder beams), all shaped `[N, size]`.

**Blocks** compile to readable vectorised Python, and *that Python is what runs*, in play and in training. "Show me the code"
shows the program itself, so the two can't differ. A separate small interpreter in the tests checks the compiler.

**Your code** only ever runs in the play process or a training process. The app watches for new frames and restarts a play
process that hangs. This isn't a sandbox.

**Deploy pack** (`robotlab deploy RUN`): `policy.onnx`, `policy.npz` (plain NumPy, no extra packages), `deploy.json`,
`run_on_robot.py` with a hardware class to fill in and safety stops, and training data (`training.csv`, `experience.npz`).
Brains that use `body_velocity` are marked "simulation only".
