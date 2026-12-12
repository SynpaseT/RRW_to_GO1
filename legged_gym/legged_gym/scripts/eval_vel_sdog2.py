"""Fixed-seed 7-command evaluation for Velocity-RRW SDog2 checkpoints.

Evaluates still, forward, backward, left, right, yaw+, and yaw- commands using
the environment's canonical `apply_velocity_command` encoder and reports actual
velocities, tracking errors, yaw center drift, still foot-lift rate, and falls.
"""

import isaacgym  # must precede torch
import torch

from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry


BENCHMARK_COMMANDS = (
    ("still", (0.0, 0.0, 0.0)),
    ("forward", (0.50, 0.0, 0.0)),
    ("backward", (-0.40, 0.0, 0.0)),
    ("left", (0.0, 0.30, 0.0)),
    ("right", (0.0, -0.30, 0.0)),
    ("yaw_left", (0.0, 0.0, 0.60)),
    ("yaw_right", (0.0, 0.0, -0.60)),
)


@torch.no_grad()
def evaluate(args):
    if args.eval_steps <= args.warmup_steps or args.warmup_steps < 0:
        raise ValueError("Require 0 <= warmup steps < eval steps")
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    if args.seed is not None:
        env_cfg.seed = args.seed
    train_cfg.runner.resume = True
    env_cfg.env.num_envs = args.num_envs if args.num_envs is not None else 16
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.max_init_terrain_level = args.row
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.init_dof_pos_ratio_range = [1.0, 1.0]
    env_cfg.domain_rand.init_base_vel_range = [0.0, 0.0]
    if args.spawn_offset_x is not None:
        max_spawn_x = env_cfg.terrain.terrain_length / 2
        if env_cfg.termination.timeout_at_finished:
            max_spawn_x = min(max_spawn_x, env_cfg.terrain.terrain_width / 2 - 0.7)
        spawn_x = args.spawn_offset_x + env_cfg.init_state.pos[0]
        if (env_cfg.terrain.selected != "TerrainRoughCurriculum" or args.col is None
                or not abs(spawn_x) < max_spawn_x):
            raise ValueError("Spawn offset requires one rough terrain column and must stay inside the reset boundary")
        env_cfg.domain_rand.init_base_pos_range = {
            "x": [args.spawn_offset_x, args.spawn_offset_x], "y": [0.0, 0.0],
        }
    env_cfg.commands.resampling_time_range = (1e9, 1e9)

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    runner, _ = task_registry.make_alg_runner(
        env=env, name=args.task, args=args, train_cfg=train_cfg, save_cfg=False
    )
    policy = runner.alg.act_play
    runner.alg.actor_critic.eval()
    runner.alg.estimator.eval()

    warmup = args.warmup_steps
    total_steps = args.eval_steps
    platform_half = env_cfg.terrain.platform_size / 2

    print(
        f"{'cmd_name':10s} | {'target (vx,vy,wz)':19s} | {'actual (vx,vy,wz)':21s} | "
        f"{'lin_err':7s} | {'ang_err':7s} | {'falls':5s} | timeouts | {'extra'} | off_pad"
    )
    print("-" * 100)

    for name, cmd in BENCHMARK_COMMANDS:
        if args.yaw_only and not name.startswith("yaw_"):
            continue
        env.terrain_levels[:] = int(min(max(args.row, 0), env.max_terrain_level - 1))
        if args.col is not None:
            env.terrain_types[:] = int(min(max(args.col, 0), env_cfg.terrain.num_cols - 1))
        env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
        if args.spawn_offset_x is not None:
            spawn_xy = env.env_origins[:, :2] + env.base_init_state[:2]
            spawn_xy[:, 0] += args.spawn_offset_x
            px, py = (spawn_xy / env_cfg.terrain.horizontal_scale).round().long().unbind(dim=1)
            env.env_origins[:, 2] = env.height_samples[px, py] * env_cfg.terrain.vertical_scale
        env.reset()
        runner.alg.actor_critic.reset()
        runner.alg.estimator.reset()

        cmd_t = env.commands.new_tensor(cmd)
        vxs, vys, wzs = [], [], []
        lin_errs, ang_errs = [], []
        falls = 0
        timeouts = 0
        measurement_resets = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        ever_reset = torch.zeros_like(measurement_resets)
        yaw_sum = torch.zeros(env.num_envs, device=env.device)
        max_drift = torch.zeros_like(yaw_sum)
        yaw_trial = name.startswith("yaw_")
        if yaw_trial:
            foot_contact_steps = torch.zeros((env.num_envs, len(env.feet_indices)), device=env.device)
            unloaded_time = torch.zeros_like(foot_contact_steps)
            max_unloaded = torch.zeros_like(foot_contact_steps)
        lift_fracs = []
        off_pad_fracs = []
        start_xy = None

        for step in range(total_steps):
            obs = env.get_observations()
            obs = env.apply_velocity_command(obs, cmd)
            actions = policy(obs.detach())
            _, _, _, dones, _ = env.step(actions.detach())
            if dones.any():
                ever_reset |= dones.bool()
                timeouts += int((dones.bool() & env.time_out_buf).sum().item())
                non_timeout = dones.bool() & (~env.time_out_buf)
                falls += int(non_timeout.sum().item())
                runner.alg.actor_critic.reset(dones)
                runner.alg.estimator.reset(dones)

            if step == warmup:
                start_xy = env.root_states[:, :2].clone()
            if step >= warmup:
                measurement_resets |= dones.bool()
                v_xy = env.base_lin_vel[:, :2]
                wz = env.base_ang_vel[:, 2]
                yaw_sum += wz
                max_drift = torch.maximum(max_drift, (env.root_states[:, :2] - start_xy).norm(dim=1))
                vxs.append(v_xy[:, 0].mean().item())
                vys.append(v_xy[:, 1].mean().item())
                wzs.append(wz.mean().item())
                lin_errs.append((v_xy - cmd_t[:2]).norm(dim=1).mean().item())
                ang_errs.append((wz - cmd_t[2]).abs().mean().item())
                contact = env.contact_forces[:, env.feet_indices, 2] > 1.0
                lifted = (~contact).float().mean().item()
                lift_fracs.append(lifted)
                if yaw_trial:
                    foot_contact_steps += contact
                    unloaded_time = torch.where(contact | dones.bool().unsqueeze(1), 0.0, unloaded_time + env.dt)
                    max_unloaded = torch.maximum(max_unloaded, unloaded_time)
                off_pad = (env.root_states[:, :2] - env.env_origins[:, :2]).abs().amax(dim=1) > platform_half
                off_pad_fracs.append(off_pad.float().mean().item())

        survived = ~measurement_resets
        drift = (env.root_states[survived, :2] - start_xy[survived]).norm(dim=1)
        extra = f"xy_disp={drift.mean().item():.2f}m" if drift.numel() else "xy_disp=n/a"
        if name == "still":
            extra += f" foot_lift={sum(lift_fracs)/len(lift_fracs):.2f}"
        elif yaw_trial:
            signed_speed = yaw_sum * cmd_t[2].sign() / len(wzs)
            passes = (~ever_reset) & (signed_speed >= 0.7 * cmd_t[2].abs()) & (max_drift <= 0.15)
            extra += f" yaw_pass={passes.sum().item()}/{env.num_envs}"
            duty = ",".join(f"{value:.0%}" for value in (foot_contact_steps.mean(dim=0) / len(wzs)).tolist())
            unload = ",".join(f"{value:.2f}" for value in max_unloaded.amax(dim=0).tolist())
            hanging = (max_unloaded >= 0.999).any(dim=1)
            supported = int((passes & ~hanging).sum())
            extra += (
                f" contact_duty_FL_FR_RL_RR={duty} max_unloaded_s={unload}"
                f" hang_ge_1s={int(hanging.sum())}/{env.num_envs} support_yaw_pass={supported}/{env.num_envs}"
            )
        print(
            f"{name:10s} | ({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}) | "
            f"({sum(vxs)/len(vxs):+.3f},{sum(vys)/len(vys):+.3f},{sum(wzs)/len(wzs):+.3f}) | "
            f"{sum(lin_errs)/len(lin_errs):7.3f} | {sum(ang_errs)/len(ang_errs):7.3f} | "
            f"{falls:5d} | {timeouts:8d} | {extra} | {sum(off_pad_fracs)/len(off_pad_fracs):.0%}"
        )


if __name__ == "__main__":
    args = get_args([
        dict(name="--row", type=int, default=0, help="Terrain difficulty row (default 0)"),
        dict(name="--col", type=int, default=None, help="Optional terrain column (None = all cols)"),
        dict(name="--spawn_offset_x", type=float, default=None, help="Override spawn x relative to the tile center (m)"),
        dict(name="--yaw_only", action="store_true", help="Evaluate only pure left and right yaw"),
        dict(name="--warmup_steps", type=int, default=50, help="Warmup steps before averaging"),
        dict(name="--eval_steps", type=int, default=200, help="Total eval steps per command"),
    ])
    evaluate(args)
