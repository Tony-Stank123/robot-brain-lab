# Robot Brain Lab

Design a brain for a simulated robot dog, train it to walk, and test it with shoves, ice and broken legs.

**Status: Phase 4 of 7.** You can steer a walking Unitree Go1 in your browser, train your own, build it an obstacle
course, and find out what knocks it down.
See [PLAN.md](PLAN.md) for the full plan and [LOG.md](LOG.md) for progress.

Results come from simulation and may not transfer to a real robot.

## Start

You need Windows 10 or 11, an NVIDIA driver from the R580 series or newer, about 5 GB of free disk, and
[uv](https://docs.astral.sh/uv/). You don't need Node.

```powershell
.\start.cmd
```

Your browser opens at http://127.0.0.1:8000. Press Ctrl+C in the window to stop. The first start downloads
several GB.

`start.cmd` keeps the Python environment in `%USERPROFILE%\.robotlab\venv`, because Windows can't load PyTorch
from very long folder names. Delete that folder to remove it.

The app opens with a **pre-trained** dog that you can steer straight away. To make your own, open **Train**, set the
sliders and press **Start training**. You'll see the score, the walking test of every saved brain, and the newest
brain in action. You can pause, close the app and continue another day. Close games first: training needs about
2.3 GB of graphics memory and 3 GB of RAM.

## Without the browser

Set the environment location once per terminal, then use `uv run`:

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$env:USERPROFILE\.robotlab\venv"
uv run robotlab stand --seconds 60
uv run pytest
```

## Train a dog to walk

This needs an NVIDIA graphics card. It took 9 to 11 minutes on an RTX 4050 laptop. Close games first.

```powershell
uv run robotlab train configs/walk.toml
```

Everything about the run is saved in its own folder inside `runs`, and it shows up in the app. `robotlab doctor`
checks that your computer is ready, and `robotlab resume runs/YOUR_RUN` continues a stopped run. Then test the brain and film it:

```powershell
uv run robotlab eval runs/YOUR_RUN/brain.pt --video walk.mp4
```

The test asks the dog to walk forward at 0.5 m/s for 10 seconds, from 10 different starts. It passes if at least 9
trials stay within 0.15 m/s without a fall, and nothing looks like cheating (dragging feet, crawling or crouching).

## From Python

```python
from robotlab.brains import StandBrain
from robotlab.simulation import Simulation

sim = Simulation("unitree_go1", StandBrain(motors=12))
for _ in range(500):  # 10 seconds, at 50 decisions per second
    sim.step()
print(sim.status())
```

## Changing the web page

The built page is committed in `src/robotlab/web_dist`. To change it you need Node 24:

```powershell
cd web
npm install
npm test
npm run build
```

If this fails with a "path too long" error, move the project to a shorter folder.

## Layout

| Path | What it is |
|---|---|
| `src/robotlab/brains.py` | The brain interface, and the standing brain |
| `src/robotlab/robots/go1/` | The robot, its motors, licence and credits |
| `src/robotlab/simulation.py` | One robot and one brain on the CPU |
| `src/robotlab/train.py`, `runs.py` | Training, its settings and its run folder |
| `src/robotlab/jobs.py`, `grade.py` | Training runs started by the app, and the test of every saved brain |
| `src/robotlab/learned.py` | Trained brains and their file format |
| `src/robotlab/evaluate.py`, `video.py` | The walking test and its video |
| `src/robotlab/physics.py` | Checks that playing and training share the same physics |
| `src/robotlab/play.py`, `server.py` | The live simulation process and the local web server |
| `web/` | The browser page |

## Credits

Unitree Go1 model: Unitree Robotics (BSD-3-Clause), via MuJoCo Menagerie and mjlab. See
[NOTICE.md](src/robotlab/robots/go1/NOTICE.md). Physics: [MuJoCo](https://mujoco.org) (Apache-2.0). Training:
[mjlab](https://github.com/mujocolab/mjlab) and [RSL-RL](https://github.com/leggedrobotics/rsl_rl). Font: Bricolage
Grotesque (SIL Open Font License 1.1).
