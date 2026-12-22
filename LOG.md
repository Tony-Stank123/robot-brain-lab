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
