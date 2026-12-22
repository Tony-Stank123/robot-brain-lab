"""Feasibility probe, NOT Phase 2: short real training run of stock mjlab Go1 task, then forward-walk trials.
usage: train_probe.py NENVS MINUTES OUT"""
import sys, time, json, os
from dataclasses import asdict
def main():
    n, mins, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    import torch, mjlab.tasks  # noqa
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.torch import configure_torch_backends
    configure_torch_backends(); T = "Mjlab-Velocity-Flat-Unitree-Go1"; dev = "cuda:0"; torch.manual_seed(0)
    c = load_env_cfg(T); c.scene.num_envs = n; c.seed = 0
    a = load_rl_cfg(T); a.logger = "tensorboard"; a.seed = 0; a.save_interval = 10**6
    os.makedirs(out, exist_ok=True)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=c, device=dev)); u = env.unwrapped
    r = load_runner_cls(T)(env, asdict(a), out, dev); r.learn(1)
    it = 1; spent = 0.0
    print("cols", u.reward_manager.active_terms, flush=True)
    def trial():
        """all robots, 0.5 m/s forward, 10 s; disturbances and early command changes off."""
        cmd = u.command_manager.get_term("twist"); pol = r.get_inference_policy(device=dev)
        ev = u.event_manager; saved = ev.apply
        ev.apply = lambda mode, *x, **k: None if mode == "interval" else saved(mode, *x, **k)
        with torch.inference_mode():
            obs, _ = env.reset(); rob = u.scene["robot"]
            fell = torch.zeros(n, dtype=torch.bool, device=dev); vs = []
            p0 = rob.data.root_link_pos_w.clone()
            for k in range(500):
                cmd.vel_command_b[:] = torch.tensor([0.5, 0., 0.], device=dev)
                for f in ("is_heading_env", "is_standing_env", "is_forward_env", "is_world_env"):
                    if hasattr(cmd, f): getattr(cmd, f)[:] = False
                cmd.time_left[:] = 100.
                obs = env.get_observations()
                obs, _, done, _ = env.step(pol(obs))
                term = u.termination_manager.terminated; fell |= term
                if k >= 50: vs.append(rob.data.root_link_lin_vel_b[:, 0].clone())
            v = torch.stack(vs).mean(0)
        ev.apply = saved
        ok = (~fell) & ((v - 0.5).abs() < 0.15)
        return dict(fell=round(fell.float().mean().item(), 3), mean_vx=round(v[~fell].mean().item(), 3) if (~fell).any() else None, ok=round(ok.float().mean().item(), 3))
    while spent < mins * 60:
        s = time.perf_counter(); r.learn(50); spent += time.perf_counter() - s; it += 50
        print("RESULT", json.dumps(dict(iter=it, env_steps=it * n * 24, train_min=round(spent / 60, 2), **trial())), flush=True)
        with torch.inference_mode(): env.reset()
    r.save(os.path.join(out, "probe.pt"))
if __name__ == "__main__": main()
