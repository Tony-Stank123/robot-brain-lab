# Robot Brain Lab

Build a brain for a simulated robot, train it, and find out what knocks it down. It runs on your own computer, in your browser.

- **Machines:** a robot dog (Unitree Go1), a drone, a rover, or your own from a MuJoCo model.
- **Brains:** visual blocks, a neural network, your own Python, or a hybrid in which a network learns on top of your blocks or code.
- **Worlds:** boxes, balls, ramps, stairs, walls, gates and ice.
- **Your own parts:** sensors, rewards and machines are files you can write.
- **Real robots:** export a trained brain with a controller and its training data.

**Results come from simulation and may not transfer to a real robot.** No exported brain has been tried on real hardware.

## The Windows app

Run `Robot Brain Lab Setup.exe` and press **Install**. It needs 64-bit Windows and about 200 MB. It has been tried on Windows 11 only. Training also needs an NVIDIA
graphics card and one bigger download, which the **Train** screen offers. [packaging/windows](packaging/windows/README.md) explains how the
setup file is made.

## Start from the source code

You need Windows 10 or 11, an NVIDIA graphics card with a driver from the R580 series or newer, about 5 GB of free disk, and
[uv](https://docs.astral.sh/uv/).

```powershell
.\start.cmd
```

Your browser opens at http://127.0.0.1:8000. The first start downloads several GB. Press Ctrl+C in the window to stop.

`start.cmd` keeps the Python environment in `%USERPROFILE%\.robotlab\venv`, because Windows can't load PyTorch from very long folder names.
Delete that folder to remove it.

## Your first ten minutes

The app opens with a **pre-trained** dog that already walks. The **Missions** box in the corner shows you around:

1. **Watch:** steer it.
2. **Test:** shove it, ice the floor, add weight, tilt the ground, or break a leg. The Arena puts two brains side by side.
3. **Build:** press **Run it** to run a brain made of blocks. Change a number and watch it change. **Show me the code** shows the Python
   that runs. That makes a copy: Python doesn't turn back into blocks.
4. **Train:** press **Start training**. A dog takes about 10 minutes on an RTX 4050 laptop. Close games first, because training needs about
   2.3 GB of graphics memory and 3 GB of RAM. You can pause, close the app and continue later.

**World** is where you place obstacles. **Lab** compares runs, shows every setting and holds the results of studies.

## For researchers

[docs/LAB.md](docs/LAB.md) covers settings, commands, the Python API, plugins and multi-seed studies.
[REPORT.md](REPORT.md) is a study made with these tools: does a hand-written instinct help a dog learn to walk?
It passed the walking test in about a third of the practice, but ended up less accurate and used more energy.

## Safety

- The app only listens on your own computer.
- Code brains, sensors and rewards are ordinary Python with full access to your files. They run in a separate process with time limits,
  which catches crashes and endless loops. **It isn't a secure sandbox.** Read a brain you got from someone else before you run it.
- Real robots can hurt people. Read the README in an exported pack before you connect anything.

## Check and change it

```powershell
$env:Path = "$env:USERPROFILE\.robotlab\venv\Scripts;$env:Path"
pytest
```

All tests take several minutes. The training tests need the graphics card. The web page is already built. To change it you need Node 24:

```powershell
cd web
npm install
npm test
npm run build
```

If that fails with a "path too long" error, move the project to a shorter folder.

| Path | What it is |
|---|---|
| `src/robotlab/simulation.py`, `play.py` | One robot on the processor, and the live view |
| `src/robotlab/labenv.py`, `tasks.py`, `train.py` | Thousands of robots on the graphics card |
| `src/robotlab/blocks.py`, `programs.py`, `learned.py` | The block compiler, code brains, sensors and rewards, and trained brains |
| `src/robotlab/evaluate.py`, `torture.py`, `study.py` | Tests and experiments |
| `src/robotlab/deploy.py` | The pack for real robots |
| `src/robotlab/robots/` | The machines |
| `src/robotlab/server.py`, `web/` | The local server and the page |

More: [design](docs/DESIGN.md), [plan](PLAN.md), [dated log](LOG.md), [ideas for later](LATER.md), [60-second demo](docs/DEMO.md),
[test with friends](docs/FRIEND_TEST.md).

## Credits

- Unitree Go1 model: Unitree Robotics (BSD-3-Clause), via MuJoCo Menagerie and mjlab. See
  [NOTICE.md](src/robotlab/robots/go1/NOTICE.md). The drone and rover were made for this project.
- Physics: [MuJoCo](https://mujoco.org) and MuJoCo Warp (Apache-2.0). Todorov, Erez and Tassa, "MuJoCo: A physics engine for
  model-based control", IROS 2012.
- Training: [mjlab](https://github.com/mujocolab/mjlab) (Apache-2.0) and [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
  (BSD-3-Clause). The learning method is PPO: Schulman and others, "Proximal Policy Optimization Algorithms",
  [arXiv:1707.06347](https://arxiv.org/abs/1707.06347), 2017.
- Page: React, Three.js, React Flow and CodeMirror (MIT). Font: Bricolage Grotesque (SIL Open Font License 1.1).
