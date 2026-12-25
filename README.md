<div align="center">

<img src="docs/media/icon.svg" width="88" alt="">

# Robot Brain Lab

**Build a brain for a simulated robot, train it on your own PC, and find out what knocks it down.**

[![Licence: MIT](https://img.shields.io/badge/licence-MIT-257de0)](LICENSE)
![Windows 10 and 11](https://img.shields.io/badge/Windows-10%20%7C%2011-257de0)
![Python 3.12](https://img.shields.io/badge/Python-3.12-257de0)
[![Physics: MuJoCo](https://img.shields.io/badge/physics-MuJoCo-257de0)](https://mujoco.org)

**[Download for Windows](https://github.com/Tony-Stank123/robot-brain-lab/releases/latest/download/Robot-Brain-Lab-Setup.exe)** (112 MB)

[See it learn](#see-it-learn) &nbsp;•&nbsp; [Any machine](#bring-your-own-machine) &nbsp;•&nbsp; [How it works](#how-it-works) &nbsp;•&nbsp; [Get started](#get-started) &nbsp;•&nbsp; [Limits](#what-it-cant-do) &nbsp;•&nbsp; [Watch the video](docs/media/demo.mp4)

<img src="docs/media/flag.webp" width="100%" alt="The app: a robot dog runs around two walls and reaches a green flag in 3.5 seconds, beside the tools to build the course">

<sub>A dog that taught itself the way to the flag. Recorded in the app at true speed.</sub>

</div>

Robot Brain Lab is a desktop app for learning how robots learn. You see a robot dog walk within a minute, and then you take it apart: push it over, build a brain from
nodes, read the Python behind it, and train a neural network with reinforcement learning on your own graphics card. There is no account and no cloud.

> [!IMPORTANT]
> Everything here happens in simulation. No brain made with this app has been tried on a real robot.

## See it learn

You place a flag and some obstacles. Thousands of copies of the robot then try to reach it. Getting closer and arriving earns points, more so when it is quick. Falling or
running out of time costs points. Nobody shows it the way.

<img src="docs/media/learning.webp" width="100%" alt="Three recordings of the same course. After 5 million steps the dog stands still. After 7.5 million it slowly walks around the walls. After 30 million it runs to the flag in 2 seconds, again and again">

<sub>One training run, started from nothing and saved along the way. True speed.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/learning-dark.svg">
  <img src="docs/media/learning-light.svg" width="100%" alt="Two charts for a dog, a four-legged machine and a rover. All reach the flag in 10 of 10 tries after 7.5 million steps. Their times then fall to 2.5, 2.4 and 6.5 seconds">
</picture>

| Machine | Started from | Practice | Reached the flag | Average time |
|---|---|---|---|---|
| Dog that can walk, steered straight at the flag | – | none on the course | 0 of 10 | – |
| Dog | nothing | 30 million steps | **10 of 10** | **2.0 s** |
| Four-legged machine from a URDF file | nothing | 15 million steps | **10 of 10** | **2.4 s** |
| Rover | nothing | 10 million steps | **10 of 10** | **6.5 s** |
| Car from a URDF file | nothing | 10 million steps | 9 of 10 | 6.2 s |
| Drone | a brain that could fly | 8 million steps | **10 of 10** | **1.4 s** |

<sub>Measured on an RTX 4050 laptop. Each row is one training run, tested from 10 fixed starts. These show that it works, not which machine is best. [All settings](docs/LAB.md#reaching-a-flag)</sub>

<img src="docs/media/training.webp" width="100%" alt="The Train screen, sped up. A dog stands still, then stumbles into walls, then runs to the flag, while the charts beside it fill up">

<sub>Ten minutes of training in eight seconds. This is a second run with another seed. It learned a little later: 2 of 10 after 7.5 million steps, 10 of 10 after 12.4 million.</sub>

### The same course from above

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/race-dark.svg">
  <img src="docs/media/race-light.svg" width="100%" alt="The course from above with three moving dots. The dog and the car go around both walls, the drone flies straight over them">
</picture>

<sub>The paths they really took in their first test, at true speed. The dog and the car had to go around. The drone found out that it can fly over the walls.</sub>

## Bring your own machine

Drop in a **URDF** or **MuJoCo** file, with its shapes, as a folder or a zip. The app finds the legs, wheels or rotors, the motors and a pose to stand in. It tells you what it had to
guess, and lets you correct it.

<img src="docs/media/import.webp" width="100%" alt="A zip file is chosen in the app, and a humanoid robot appears, standing, beside a list of what the app found in the file">

<sub>A Unitree G1 humanoid with 29 motors. About ten seconds of reading are cut out.</sub>

Then train it like any other machine:

<img src="docs/media/machines.webp" width="100%" alt="Four recordings: a humanoid walks, a car steers around a box to the flag, a four-legged machine runs to the flag, and a drone flies over a wall to the flag">

To try it now, use the six-legged [samples/spider.urdf](samples/spider.urdf).

## What else is inside

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/media/shoves.webp" alt="Two dogs side by side are shoved. One falls over and gets up. Then one leg goes limp and the other dog falls">
<b>Find out what breaks it.</b> Shove it, ice the floor, add weight, make a leg limp. Two brains can face the same trouble side by side.
</td>
<td width="50%" valign="top">
<img src="docs/media/nodes.webp" alt="A brain made of connected nodes runs, and the dog's walk changes when a number is changed">
<b>Build a brain from nodes.</b> Change a number and the walk changes. One click turns the nodes into Python that you can edit.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/pictures/learn.png" alt="The first lesson, with its goals ticked off beside the walking dog">
<b>Ten short lessons.</b> From steering to training and exporting, with goals that the app checks itself.
</td>
<td width="50%" valign="top">
<img src="docs/pictures/code.png" alt="The Python code behind a trained brain">
<b>Nothing hidden.</b> Read the code behind every brain, and export it as a project that runs without this app.
</td>
</tr>
</table>

You can also write your own sensors and rewards, build worlds with ramps, stairs and ice, and run studies over several seeds.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/loop-dark.svg">
  <img src="docs/media/loop-light.svg" width="100%" alt="A loop that runs 50 times a second: feel, decide, move, physics. Points for getting closer and points lost for failing go to a Learn step, which returns a slightly better brain">
</picture>

In training, 4096 copies do this at the same time on the graphics card. Brains are saved along the way, and each one takes a separate test on the processor, with
the same starts every time. That keeps a rising score from hiding a robot that can't do its job.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/parts-dark.svg">
  <img src="docs/media/parts-light.svg" width="100%" alt="The page talks to a local server. The server runs one live robot on the processor, training on the graphics card, tests of the saved brains, and the export. Machines are built in or come from a file">
</picture>

### A study made with it

Does it help to give a robot a hand-written walk to start from? Five dogs were trained each way. The hybrids passed the walking test after a third of the practice, but
ended up less accurate and used more energy. [Read the report](REPORT.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/study-dark.svg">
  <img src="docs/media/study-light.svg" width="100%" alt="Walking speed against practice. Hybrids reach the asked speed at about 3 million steps, learning alone at about 12 million, and learning alone ends closer to it">
</picture>

<sub>Averages of five dogs each. The bands are 95% confidence intervals.</sub>

## Get started

| | You need |
|---|---|
| To use it | 64-bit Windows 10 or 11. So far it has only run on one PC, with Windows 11 |
| To train on the graphics card | An NVIDIA card with a driver from the R580 series or newer, 2.3 GB of free graphics memory and 3 GB of RAM |

### The Windows app

1. Download [Robot-Brain-Lab-Setup.exe](https://github.com/Tony-Stank123/robot-brain-lab/releases/latest/download/Robot-Brain-Lab-Setup.exe) (112 MB) and open it. It needs no administrator rights.
2. Windows will probably say "Windows protected your PC", because the file isn't signed: a certificate costs money. If you trust this project, choose **More info**, then
   **Run anyway**. A PC with Smart App Control turned on may refuse it.
3. To train on an NVIDIA card, open **Train** in the app and let it download the extra parts (2.4 GB). Everything else works without them.

To check your download, compare its SHA-256 with the one on the [release page](https://github.com/Tony-Stank123/robot-brain-lab/releases/latest). To remove the app, use **Installed apps** in Windows. Your own work stays in
`%USERPROFILE%\Robot Brain Lab`. [packaging/windows](packaging/windows/README.md) explains how the file is made.

### From the source code

This way needs the NVIDIA card, about 5 GB of disk and [uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/Tony-Stank123/robot-brain-lab
cd robot-brain-lab
.\start.cmd
```

Your browser opens at http://127.0.0.1:8000. The first start downloads several GB. Press Ctrl+C in the window to stop. The Python environment is kept in
`%USERPROFILE%\.robotlab\venv`, because Windows can't load PyTorch from very long folder names. Delete that folder to remove it.

### Your first ten minutes

1. **Learn:** press **Start lesson 1**, or look around by yourself.
2. **Watch:** steer the robot with the round pad or the arrow keys.
3. **Test:** choose **Brutal** and shove it.
4. **World:** press **Open**, choose **Flag course**, then **Watch one that can**.
5. **Train:** press **Train it to reach the flag**. It takes 5 to 10 minutes on an RTX 4050 laptop. Close games first.

## What it can't do

- **Real robots:** untested. Motors lag and sensors are noisy, so expect a gap. [Read the warnings](#safety) first.
- **Rough ground:** training happens on flat floors. The ready-made dog slows from 0.49 to 0.12 m/s on a 10 degree hill.
- **Machines:** arms come in, but there is no task for them yet. Ball joints, tank tracks, water and wings don't work. If a file doesn't say how strong its motors
  are, the app estimates it.
- **Mac and Linux:** not yet.

## Safety

- The app only listens on your own computer.
- Brains, sensors and rewards written as code are ordinary Python with full access to your files. They run in a separate process with time limits, which catches crashes and endless
  loops. **It isn't a secure sandbox.** Read a brain you got from someone else before you run it.
- Real robots can hurt people. Read the README in an exported pack before you connect anything.

## Documentation

| | |
|---|---|
| [Lab guide](docs/LAB.md) | Settings, commands, Python API, your own machines, studies |
| [Report](REPORT.md) | Does a hand-written instinct help a dog learn to walk? |
| [Design](docs/DESIGN.md), [plan](PLAN.md) | How it looks and why it was built this way |
| [Log](LOG.md), [ideas for later](LATER.md) | What was built, measured, broken and left out |
| [Test it with friends](docs/FRIEND_TEST.md), [sharing it](docs/SELLING.md) | Finding out if anyone wants it |

<details>
<summary><b>Working on the code</b></summary>

<br/>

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

If that fails with a "path too long" error, move the project to a shorter folder. The charts on this page are drawn from measured results by
`python tools/readme_charts.py`.

| Path | What it is |
|---|---|
| `src/robotlab/simulation.py`, `play.py` | One robot on the processor, and the live view |
| `src/robotlab/labenv.py`, `tasks.py`, `train.py` | Thousands of robots on the graphics card |
| `src/robotlab/blocks.py`, `programs.py`, `learned.py` | The node compiler, code brains, sensors and rewards, and trained brains |
| `src/robotlab/evaluate.py`, `torture.py`, `study.py` | Tests and experiments |
| `src/robotlab/deploy.py`, `project.py` | The pack for real robots, and the project for GitHub |
| `src/robotlab/tune.py` | Practice without a graphics card |
| `src/robotlab/robots/`, `importer.py` | The machines, and bringing in new ones |
| `src/robotlab/flag.py` | The way to the flag, and its points |
| `src/robotlab/server.py`, `web/` | The local server and the page |

</details>

## Licence and credits

[MIT](LICENSE): use it, change it and share it, as long as the licence text stays with it. The parts made by others keep their own licences. Most of the code was written with an
AI assistant, Claude.

- **Robots:** the Go1 model is by Unitree Robotics (BSD-3-Clause), via MuJoCo Menagerie and mjlab, see [NOTICE.md](src/robotlab/robots/go1/NOTICE.md). The G1 in the recordings
  is also theirs and isn't included. This project has no connection to Unitree. The drone and rover were made for it.
- **Physics:** [MuJoCo](https://mujoco.org) and MuJoCo Warp (Apache-2.0). Todorov, Erez and Tassa, "MuJoCo: A physics engine for model-based control", IROS 2012.
- **Training:** [mjlab](https://github.com/mujocolab/mjlab) (Apache-2.0) and [RSL-RL](https://github.com/leggedrobotics/rsl_rl) (BSD-3-Clause). The method is PPO: Schulman and
  others, "Proximal Policy Optimization Algorithms", [arXiv:1707.06347](https://arxiv.org/abs/1707.06347), 2017.
- **Page:** React, Three.js, React Flow and CodeMirror (MIT). Font: Mona Sans (SIL Open Font License 1.1). Icons: Fluent UI System Icons (MIT).
