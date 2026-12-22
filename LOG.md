# Log

## 2026-12-22: Phase 0

**Checked.** Windows 11 Home, i5-13420H, RTX 4050 Laptop 6 GB, 15.6 GB RAM, 73 GB free disk.
WSL2 is installed but has no Linux distribution.

**Found.** MuJoCo Playground has moved from JAX/MJX to MuJoCo Warp and PyTorch. Its Go1 walking
task now lives in the older `rss2025` folder. JAX doesn't support NVIDIA GPUs on native
Windows. Warp does.

**Measured.** Installed mjlab 1.6.2 with CUDA PyTorch in a throwaway environment and ran real PPO
training on native Windows: 16,300 / 28,200 / 39,700 robot-steps per second with
1,024 / 2,048 / 4,096 robots. The highest video memory use was 2.1 GB. CPU physics alone reached
18,400 per second on 12 threads. The scripts and exact package list are in `feasibility/`.

**Trap.** mjlab logs to Weights & Biases, a cloud service, by default. It was disabled for every
run here and must stay disabled in the app.

**Trial training run** (one seed, stock mjlab settings, 8.1 minutes, 19.8 million steps). At 2 minutes the
dog stood still. By 6 minutes it averaged 0.50 m/s when asked for 0.5, with no falls across 4,096
robots. A 10-robot replay showed a trot. This is evidence of feasibility, not a Phase 2 pass.

**Proposed.** mjlab instead of Playground/MJX, Unitree Go1, and a precise walking test. Waiting for
approval.

**Not done.** No app code. Full CPU training speed, WSL2 speed and same-seed repeatability have
not been measured.

## 2026-12-22: Phase 1

**Built.** The brain interface, the Go1 robot, a CPU simulation, a separate real-time play process, a local
server and the 3D page. `start.cmd` runs it all. Work is on the branch `phase-1-standing-dog`.

**Problems found and fixed**

- *Path too long.* PyTorch can't load from this very long project folder. The Python environment now lives in
  `%USERPROFILE%\.robotlab\venv`, and the built web page is committed so the app doesn't need Node.
- *The dog slowly sank.* Holding fixed joint targets isn't enough, because the motors act like soft springs: it
  tilted 9.5 degrees after a minute. The standing brain now senses the sag and corrects it. A first version
  swayed by 7 cm, so the correction was slowed from 0.05 to 0.02 per decision.
- *Clipping would have changed the physics.* An early version limited targets to the joint range. Training doesn't,
  so that was removed.
- *A third of the frames were lost.* Short sleeps are rounded up on Windows, giving 32 updates per second instead
  of 50. The server now sends each frame as it arrives: 50.2 per second, none skipped in a 4-second check.

**Same physics.** A test compares about 60 physics settings with the model mjlab trains on, and finds no differences.
It covers settings only. CPU and GPU engines may still round differently; that is a Phase 2 test.

**Changed from the design.** Status messages share the `/ws/view` connection for now. `/ws/metrics` arrives with
training. The security token is a cookie set by our own page, so there is nothing to copy.

**Measured.** The app uses about 1.3 GB of RAM just after starting, mostly PyTorch loaded in two processes, and
under 5% of one CPU core. That RAM counts against training, so it's worth reducing in Phase 3 if memory gets tight.

**Tests.** 49 Python and 6 web tests pass. Breaking the origin and cookie checks on purpose makes their tests fail.
