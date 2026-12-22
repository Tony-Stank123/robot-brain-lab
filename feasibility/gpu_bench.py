"""Real PPO iterations on the Go1 flat task at one env count. usage: gpu_bench.py NENVS ITERS [cuda:0|cpu]"""
import sys, time, json, tempfile, traceback
from dataclasses import asdict
def main():
    n, iters = int(sys.argv[1]), int(sys.argv[2]); dev = sys.argv[3] if len(sys.argv) > 3 else "cuda:0"
    t0 = time.perf_counter()
    import torch, mjlab.tasks  # noqa
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.torch import configure_torch_backends
    configure_torch_backends(); torch.manual_seed(0)
    T = "Mjlab-Velocity-Flat-Unitree-Go1"
    c = load_env_cfg(T); c.scene.num_envs = n; c.seed = 0
    a = load_rl_cfg(T); a.logger = "tensorboard"; a.seed = 0; a.save_interval = 10**6
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=c, device=dev))
    r = load_runner_cls(T)(env, asdict(a), tempfile.mkdtemp(), dev)
    built = time.perf_counter() - t0
    r.learn(2)  # warm-up: kernel compilation, allocator
    if dev != "cpu": torch.cuda.synchronize()
    t1 = time.perf_counter(); r.learn(iters)
    if dev != "cpu": torch.cuda.synchronize()
    dt = time.perf_counter() - t1
    out = dict(dev=dev, n=n, iters=iters, startup_s=round(built,1), s_per_iter=round(dt/iters,3),
        env_steps_per_s=round(n*a.num_steps_per_env*iters/dt), step_dt=env.unwrapped.step_dt)
    if dev != "cpu":
        f, t = torch.cuda.mem_get_info(); out |= dict(vram_used_MiB=round((t-f)/2**20), vram_total_MiB=round(t/2**20), torch_peak_MiB=round(torch.cuda.max_memory_allocated()/2**20))
    print("RESULT", json.dumps(out), flush=True)
if __name__ == "__main__":
    main()
