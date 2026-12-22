"""Run one brain from the same 10 starts in both physics engines and compare.

Training uses MuJoCo Warp on the graphics card. Watching and testing use MuJoCo on the processor.
Usage: python tools/compare_physics.py runs/.../brain.pt
"""

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import torch

from robotlab.evaluate import WALK_FLAT, start_for
from robotlab.learned import SENSES, LearnedBrain
from robotlab.runs import TrainConfig, write_json
from robotlab.simulation import Simulation
from robotlab.train import task_config

STEPS = round(WALK_FLAT.seconds * 50)


def main(path: Path) -> None:
    from mjlab.envs import ManagerBasedRlEnv

    device, n = "cuda:0", WALK_FLAT.trials
    brain = LearnedBrain.load(path)
    config, _ = task_config(TrainConfig(robots=n, steps=n * 24))
    config.observations["actor"].enable_corruption = False  # no sensor noise
    config.events, config.curriculum = {}, {}  # no pushes, no random friction or weight
    with contextlib.redirect_stdout(io.StringIO()):
        env = ManagerBasedRlEnv(cfg=config, device=device)
        env.reset()
    robot, twist = env.scene["robot"], env.command_manager.get_term("twist")
    sims = [Simulation(brain.info["robot"], brain) for _ in range(n)]
    for i, sim in enumerate(sims):
        sim.reset(start_for(WALK_FLAT, i, sim.motors))
        sim.command = WALK_FLAT.command

    def on_gpu(x) -> torch.Tensor:
        return torch.tensor(np.array(x), dtype=torch.float32, device=device)

    origins = env.scene.env_origins
    pose = on_gpu([s.data.qpos[:7] for s in sims])
    pose[:, :3] += origins
    robot.write_root_link_pose_to_sim(pose)
    robot.write_root_link_velocity_to_sim(on_gpu([s.data.qvel[:6] for s in sims]))
    joints, _ = robot.find_joints(list(sims[0].robot.motors), preserve_order=True)
    angles = on_gpu([s.data.qpos[s._qpos] for s in sims])
    robot.write_joint_state_to_sim(angles, torch.zeros_like(angles), joint_ids=joints)
    env.sim.forward()

    speeds, fell, joint_gap = {"gpu": [], "cpu": []}, torch.zeros(n, dtype=torch.bool), []
    first_gap = None
    for _ in range(STEPS):
        twist.vel_command_b[:] = on_gpu(WALK_FLAT.command)
        twist.time_left[:] = 100
        for flag in ("is_heading_env", "is_standing_env", "is_forward_env", "is_world_env"):
            getattr(twist, flag)[:] = False
        gpu_senses = env.observation_manager.compute(update_history=True)["actor"].cpu()
        cpu_all = [s.observe() for s in sims]
        cpu_senses = torch.cat([torch.cat([o[k] for k in SENSES], dim=1) for o in cpu_all])
        if first_gap is None:
            sizes = list(SENSES.values())
            gaps = (gpu_senses - cpu_senses).abs().split(sizes, dim=1)
            first_gap = {k: float(g.max()) for k, g in zip(SENSES, gaps, strict=True)}
        joint_gap.append(float((gpu_senses[:, 9:21] - cpu_senses[:, 9:21]).abs().mean()))
        senses = dict(zip(SENSES, gpu_senses.split(list(SENSES.values()), dim=1), strict=True))
        env.step(brain.act(senses).to(device))
        fell |= env.termination_manager.terminated.cpu()
        for sim in sims:
            sim.step()
        speeds["gpu"].append(robot.data.root_link_lin_vel_b[:, 0].cpu().numpy())
        speeds["cpu"].append([s.body_velocity()[0] for s in sims])
    gpu, cpu = (np.mean(speeds[k], axis=0) for k in ("gpu", "cpu"))
    result = {
        "largest_difference_in_first_senses": first_gap,
        "average_joint_difference_rad": {
            f"{k / 50:g} s": joint_gap[k] for k in (1, 5, 25, 50, 250, 499)
        },
        "falls": {"gpu": int(fell.sum()), "cpu": sum(s.status().fallen for s in sims)},
        "speed_gpu": gpu.round(4).tolist(),
        "speed_cpu": cpu.round(4).tolist(),
        "average_speed_difference": float(np.abs(gpu - cpu).mean()),
    }
    print(result)
    write_json(path.with_name("cpu_vs_gpu.json"), result)
    env.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
