# Phase 0 feasibility scripts

Throwaway scripts behind the numbers in PLAN.md. They are not part of the app.
`requirements-measured.txt` lists the exact packages used (Python 3.12, Windows, CUDA 13.2 PyTorch).
Set `WANDB_MODE=disabled` before running them.

- `gpu_bench.py 4096 8`: training speed and video memory
- `cpu_bench.py`: CPU physics speed
- `train_probe.py 4096 8 out`: trains for 8 minutes with walking trials
- `replay_probe.py out/probe.pt`: replay frames and footstep pattern
- `results.txt`: raw output (CPU lines copied from the console)
