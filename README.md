# Robot Brain Lab

Build a brain for a simulated robot, train it, and find out what knocks it down. It runs on your own computer.

![A robot dog in front of stairs, with the tools to build a world beside it](docs/pictures/world.png)

- **Lessons:** ten short ones with goals the app checks, from steering a robot to training and exporting your own brain.
- **Machines:** a robot dog (Unitree Go1), a drone, a rover, or almost any other: bring in a URDF or MuJoCo file and the app works out the rest.
- **Reach the flag:** place a flag behind obstacles and let the machine learn to get there. It loses points for failing, and earns more the faster it is.
- **Brains:** connected nodes, a neural network, your own Python, or a hybrid in which a network learns on top of your nodes or code.
- **Worlds:** boxes, balls, ramps, stairs, walls, gates, ice and a flag.
- **Your own parts:** sensors, rewards and machines are files you can write.
- **Nothing hidden:** **Code** shows the Python behind every brain, and **Export** makes a project for GitHub or a pack for a real robot.

**Results come from simulation and may not transfer to a real robot.** No exported brain has been tried on real hardware.

## The Windows app

There is no download here yet. [packaging/windows](packaging/windows/README.md) explains how to make the setup file, `Robot Brain Lab Setup.exe`. Run it and press **Install**. It needs 64-bit Windows and about 200 MB. It has been tried on one PC with Windows 11. Training also needs an NVIDIA
graphics card and one bigger download, which the **Train** screen offers.

## Start from the source code

You need Windows 10 or 11, an NVIDIA graphics card with a driver from the R580 series or newer, about 5 GB of free disk, and
[uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/Tony-Stank123/robot-brain-lab
cd robot-brain-lab
.\start.cmd
```

Your browser opens at http://127.0.0.1:8000. The first start downloads several GB. Press Ctrl+C in the window to stop.

`start.cmd` keeps the Python environment in `%USERPROFILE%\.robotlab\venv`, because Windows can't load PyTorch from very long folder names.
Delete that folder to remove it.

## Your first ten minutes

The app opens on **Learn**, with a **pre-trained** dog that already walks. Press **Start lesson 1** and follow the goals, or look around by yourself:

1. **Watch:** steer the robot with the round pad or the arrow keys.
2. **Test:** shove it, ice the floor, add weight, tilt the ground, or break a leg. You can put two brains side by side.
3. **Build:** press **Run** to run a brain made of nodes. Change a number and watch the robot change. **Practise** lets the computer look for better
   numbers, on any PC. **To code** turns your nodes into Python. That makes a copy: Python doesn't turn back into nodes.
4. **Train:** look at the example run, or press **New training**. A dog takes about 10 minutes on an RTX 4050 laptop. Close games first, because training
   needs about 2.3 GB of graphics memory and 3 GB of RAM. You can pause, close the app and continue later.

**World** is where you place obstacles and the flag. **Watch one that can** shows a dog that already learned to reach it. To use another robot, open the list of
machines at the top and choose **Bring in a machine**. **Lab** compares runs, shows every setting and holds the results of studies. After the last lesson, the app
suggests where to go next: free courses, tools professionals use, and small robots you can build.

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
| `src/robotlab/deploy.py`, `project.py` | The pack for real robots, and the project for GitHub |
| `src/robotlab/tune.py` | Practice without a graphics card |
| `src/robotlab/robots/`, `importer.py` | The machines, and bringing in new ones |
| `src/robotlab/flag.py` | The way to the flag, and its points |
| `src/robotlab/server.py`, `web/` | The local server and the page |

More: [design](docs/DESIGN.md), [plan](PLAN.md), [dated log](LOG.md), [ideas for later](LATER.md), [60-second demo](docs/DEMO.md),
[test with friends](docs/FRIEND_TEST.md), [selling or sharing it](docs/SELLING.md).

## Licence

[MIT](LICENSE): use it, change it and share it, as long as the licence text stays with it. The parts made by others keep their own licences.
Most of the code was written with an AI assistant, Claude.

## Credits

- Unitree Go1 model: Unitree Robotics (BSD-3-Clause), via MuJoCo Menagerie and mjlab. See
  [NOTICE.md](src/robotlab/robots/go1/NOTICE.md). The drone and rover were made for this project.
- Physics: [MuJoCo](https://mujoco.org) and MuJoCo Warp (Apache-2.0). Todorov, Erez and Tassa, "MuJoCo: A physics engine for
  model-based control", IROS 2012.
- Training: [mjlab](https://github.com/mujocolab/mjlab) (Apache-2.0) and [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
  (BSD-3-Clause). The learning method is PPO: Schulman and others, "Proximal Policy Optimization Algorithms",
  [arXiv:1707.06347](https://arxiv.org/abs/1707.06347), 2017.
- Page: React, Three.js, React Flow and CodeMirror (MIT). Font: Mona Sans (SIL Open Font License 1.1). Icons: Fluent UI System Icons (MIT).
