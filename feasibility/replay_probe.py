"""Replay the feasibility checkpoint: 10 robots, 0.5 m/s, 10 s. Saves frames and foot-contact pattern."""
import sys, numpy as np, tempfile
from dataclasses import asdict
def main():
    import torch, mjlab.tasks, imageio.v3 as iio  # noqa
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    T = "Mjlab-Velocity-Flat-Unitree-Go1"; dev = "cuda:0"; torch.manual_seed(1)
    c = load_env_cfg(T, play=True); c.scene.num_envs = 10; c.seed = 1; c.events.pop("push_robot", None)
    a = load_rl_cfg(T); a.logger = "tensorboard"
    u = ManagerBasedRlEnv(cfg=c, device=dev, render_mode="rgb_array"); env = RslRlVecEnvWrapper(u)
    r = load_runner_cls(T)(env, asdict(a), tempfile.mkdtemp(), dev); r.load(sys.argv[1]); pol = r.get_inference_policy(device=dev)
    cmd = u.command_manager.get_term("twist"); rob = u.scene["robot"]; fr, con, h, v = [], [], [], []; fell = torch.zeros(10, dtype=torch.bool, device=dev)
    with torch.inference_mode():
        env.reset()
        for k in range(500):
            cmd.vel_command_b[:] = torch.tensor([0.5, 0., 0.], device=dev); cmd.time_left[:] = 100.
            for f in ("is_heading_env", "is_standing_env", "is_forward_env", "is_world_env"): getattr(cmd, f)[:] = False
            obs, _, d, _ = env.step(pol(env.get_observations())); fell |= u.termination_manager.terminated
            con.append((u.scene["feet_ground_contact"].data.found[:, :4] > 0).cpu().numpy()); h.append(rob.data.root_link_pos_w[:, 2].cpu().numpy()); v.append(rob.data.root_link_lin_vel_b[:, 0].cpu().numpy())
            if 200 <= k < 248 and k % 6 == 0: fr.append(u.render())
    con, h, v = np.array(con), np.array(h), np.array(v)[50:]
    print("RESULT fell", int(fell.sum()), "of 10; mean vx per robot", v.mean(0).round(2), "height min/mean", h[50:].min().round(3), h[50:].mean().round(3))
    print("RESULT share of time each foot (FR FL RR RL) is down", con[50:].mean((0, 1)).round(2), "touchdowns/s per foot", ((con[51:] & ~con[50:-1]).sum(0) / 9).mean(0).round(1))
    for f in range(4): print("FR FL RR RL".split()[f], "".join("#" if x else "." for x in con[200:300, 0, f]))
    fr = [f if f.ndim == 3 else f[0] for f in fr]; iio.imwrite("replay.png", np.vstack([np.hstack(fr[:4]), np.hstack(fr[4:8])]))
if __name__ == "__main__": main()
