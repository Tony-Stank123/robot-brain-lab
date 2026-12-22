"""Plain CPU MuJoCo physics, Go1 flat model from the same mjlab scene, threaded rollout."""
import time, os, numpy as np, mujoco
from mujoco import rollout
import mjlab.tasks
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
c = load_env_cfg("Mjlab-Velocity-Flat-Unitree-Go1"); c.scene.num_envs = 1
env = ManagerBasedRlEnv(cfg=c, device="cpu"); m = env.sim.mj_model; dec = c.decimation
d0 = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d0, 0) if m.nkey else None; mujoco.mj_forward(m, d0)
ns = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS); s = np.zeros(ns); mujoco.mj_getState(m, d0, s, mujoco.mjtState.mjSTATE_FULLPHYSICS)
base = m.key_ctrl[0] if m.nkey else np.zeros(m.nu)
print("timestep", m.opt.timestep, "decimation", dec, "nq", m.nq, "nv", m.nv, "nu", m.nu)
rng = np.random.default_rng(0); T = 200
for th in (1, 4, 8, 12):
    B = 24 * th; ctrl = base + 0.1 * rng.standard_normal((B, T, m.nu)); datas = [mujoco.MjData(m) for _ in range(th)]
    best = 0
    for _ in range(3):
        t = time.perf_counter(); rollout.rollout(m, datas, np.tile(s, (B, 1)), ctrl); best = max(best, B*T/(time.perf_counter()-t))
    print(f"RESULT threads={th} physics_steps/s={best:,.0f} control_steps/s={best/dec:,.0f}", flush=True)
