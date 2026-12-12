"""Measure SDog2 policy standing and gait onset on the flat Perlin row."""

import math

import isaacgym
import torch

from legged_gym.envs import task_registry
from legged_gym.utils import get_args


@torch.no_grad()
def evaluate(args):
    cfg, train_cfg = task_registry.get_cfgs(args.task)
    cfg.env.num_envs = 8
    cfg.terrain.num_rows = cfg.terrain.num_cols = 2
    cfg.terrain.horizontal_scale = 0.05
    cfg.terrain.curriculum = False
    cfg.domain_rand.push_robots = False
    cfg.domain_rand.init_base_pos_range = dict(x=[0., 0.], y=[0., 0.])
    cfg.domain_rand.init_base_rot_range = dict(roll=[0., 0.], pitch=[0., 0.], yaw=[0., 0.])
    cfg.domain_rand.init_base_vel_range = [0., 0.]
    cfg.domain_rand.init_dof_pos_ratio_range = [1., 1.]
    cfg.domain_rand.init_dof_vel_range = [0., 0.]
    cfg.sim.physx.max_gpu_contact_pairs = 2**17
    cfg.sim.physx.default_buffer_size_multiplier = 2

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=cfg)
    env.terrain_levels.zero_()
    env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
    env.reset()
    train_cfg.runner.resume = True
    runner, _ = task_registry.make_alg_runner(env=env, name=args.task, args=args,
                                              train_cfg=train_cfg, save_cfg=False)
    runner.alg.actor_critic.eval()
    runner.alg.estimator.eval()

    def no_reset():
        env.reset_buf.zero_()
        env.time_out_buf.zero_()

    env.check_termination = no_reset
    warmup = round(2. / env.dt)
    measure = round(args.duration / env.dt)
    contacts, velocities, foot_z = [], [], []
    for i in range(warmup + measure):
        obs = env.get_observations().clone()
        obs[:, 9:12] = 0.
        obs[:, 48] = 0.
        env.step(runner.alg.act_play(obs))
        if i >= warmup:
            contacts.append(env.contact_forces[:, env.feet_indices, 2] > 1.)
            velocities.append(env.base_lin_vel[:, :2].norm(dim=1))
            feet = env.all_rigid_body_states.reshape(env.num_envs, -1, 13)
            foot_z.append(feet[:, env.feet_indices, 2])

    contacts = torch.stack(contacts)
    foot_z = torch.stack(foot_z)
    # One-frame contact filtering plus height gate avoids counting sensor flicker.
    contact_filtered = contacts[1:] | contacts[:-1]
    foot_home = foot_z.quantile(0.1, dim=0)
    swing = ~contact_filtered & (foot_z[1:] > foot_home + 0.02)
    lifts = (swing[1:] & ~swing[:-1]).sum().item()
    contact_frac = contact_filtered.all(dim=2).float().mean().item()
    lift_hz = lifts / (env.num_envs * (measure - 2) * env.dt)
    speed = torch.stack(velocities).mean().item()

    # Feed a body-frame forward goal, the same convention as keyboard replay.
    onset = torch.full((env.num_envs,), math.inf, device=env.device)
    streak = torch.zeros(env.num_envs, device=env.device, dtype=torch.int)
    for i in range(round(2. / env.dt)):
        obs = env.get_observations().clone()
        obs[:, 9:12] = 0.
        obs[:, 9] = env.commands_scale[0]
        obs[:, 48] = 3.
        env.step(runner.alg.act_play(obs))
        streak = torch.where(env.base_lin_vel[:, 0] > 0.15, streak + 1, 0)
        started = streak >= round(0.2 / env.dt)
        onset[onset.isinf() & started] = (i + 1) * env.dt

    print(f"all_4_feet_contact_frac={contact_frac:.3f}  target > 0.95")
    print(f"foot_lifts_hz_per_robot={lift_hz:.3f}  target < 0.05")
    print(f"mean_xy_speed_m_s={speed:.3f}  target < 0.03")
    print(f"forward_response_within_2s={onset.isfinite().sum().item()}/{env.num_envs}")
    if onset.isfinite().any():
        print(f"median_forward_response_s={onset[onset.isfinite()].median().item():.2f}")
    print(f"idle_targets_met={contact_frac > 0.95 and lift_hz < 0.05 and speed < 0.03}")


if __name__ == "__main__":
    args = get_args([dict(name="--duration", type=float, default=10., help="Idle measurement seconds")])
    if not args.headless or args.duration < 1.0 or args.num_envs not in (None, 8):
        raise ValueError("Use --headless, --duration >= 1, and omit --num_envs (uses 8)")
    evaluate(args)
