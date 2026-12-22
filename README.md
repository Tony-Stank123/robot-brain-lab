# Robot Brain Lab

Design a brain for a simulated robot dog, train it to walk, and test it with shoves, ice and broken legs.

**Status: Phase 1 of 7.** You can watch a Unitree Go1 stand, live, in your browser. Training comes next.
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

## Without the browser

Set the environment location once per terminal, then use `uv run`:

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$env:USERPROFILE\.robotlab\venv"
uv run robotlab stand --seconds 60
uv run pytest
```

Or from Python:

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
| `src/robotlab/physics.py` | Checks that playing and training share the same physics |
| `src/robotlab/play.py`, `server.py` | The live simulation process and the local web server |
| `web/` | The browser page |

## Credits

Unitree Go1 model: Unitree Robotics (BSD-3-Clause), via MuJoCo Menagerie and mjlab. See
[NOTICE.md](src/robotlab/robots/go1/NOTICE.md). Physics: [MuJoCo](https://mujoco.org) (Apache-2.0). Font: Bricolage
Grotesque (SIL Open Font License 1.1).
