"""Dedicated playback script for SDog2 (and A1) Robust Robot Walker checkpoints.

Supports all SDog2 RRW tasks cleanly:
- sdog2_remotegoal (flat goal tracking)
- sdog2_rc27bar_stage1 / sdog2_rc27bar_stage2 (8x8m RC27 L0..L9 bar rings)
- sdog2_rc27bar_track (5x60m straight RC27 bar evaluation track)
"""

import math
import time
import curses
import numpy as np
import isaacgym  # must precede torch
from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import get_euler_xyz
import torch

from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
from rrw_teleop import TerminalTeleop


class KeyboardGoal:
    # Directions use the robot's frame: +x forward, +y left.
    keys = (
        (gymapi.KEY_W, "forward", (1, 0)),
        (gymapi.KEY_S, "backward", (-1, 0)),
        (gymapi.KEY_A, "left", (0, 1)),
        (gymapi.KEY_D, "right", (0, -1)),
        (gymapi.KEY_SPACE, "stop", (0, 0)),
    )
    turn_step = math.radians(45)
    turn_tolerance = math.radians(8)

    def __init__(self, speed, obs):
        self.speed = speed
        self.target = obs.new_zeros(2)
        self.moving = False
        self.heading_target = None

    def set_direction(self, direction):
        # A two-second lookahead converts nominal speed to a local displacement.
        self.target[:] = self.target.new_tensor(direction) * (2.0 * self.speed)
        self.moving = any(direction)
        self.heading_target = None

    def turn(self, yaw, direction):
        self.set_direction((0, 0))
        self.heading_target = yaw + direction * self.turn_step

    def apply(self, obs, scale, yaw=None):
        target = self.target
        moving = self.moving
        if self.heading_target is not None:
            error = (self.heading_target - yaw + math.pi) % (2 * math.pi) - math.pi
            if abs(error) <= self.turn_tolerance:
                self.heading_target = None
                print("Keyboard heading reached.")
            else:
                # Goal heading is learned from the XY goal direction, not a yaw channel.
                target = self.target.new_tensor((math.cos(error), math.sin(error))) * self.speed
                moving = True
        obs = obs.clone()
        obs[:, 9:11] = target * scale[:2]
        obs[:, 11] = 0.0  # This RRW policy uses planar goals, without a yaw goal.
        obs[:, 48] = 3.0 if moving else 0.0
        return obs


def _apply_track_guidance(env, obs, step_idx, target_position):
    positions = env.root_states[:, :3].cpu().numpy()
    directions = target_position - positions[:, :2]
    directions[:, 1] = np.clip(directions[:, 1], -3.0, 3.0)
    if env.viewer:
        env._draw_guide_position(target_position)
    _, _, current_angles = get_euler_xyz(env.root_states[:, 3:7])
    current_angles = current_angles.cpu().numpy()
    cos_a = np.cos(-current_angles)
    sin_a = np.sin(-current_angles)
    local_x = cos_a * directions[:, 0] - sin_a * directions[:, 1]
    local_y = sin_a * directions[:, 0] + cos_a * directions[:, 1]
    local_dir = np.stack([local_x, local_y], axis=1)
    local_dir[:, 0] = np.clip(local_dir[:, 0], -4.0, 4.0)
    local_dir[:, 1] = np.clip(local_dir[:, 1], -2.0, 2.0)
    local_dir = torch.tensor(local_dir, dtype=torch.float32, device=env.device)

    if step_idx < 100:
        obs[:, 9] = 0.0
        obs[:, 10] = 0.0
        obs[:, 48] = 0.0
    else:
        obs[:, 9] = local_dir[:, 0]
        obs[:, 10] = local_dir[:, 1] * 2.0
        obs[:, 48] = 3.0


@torch.no_grad()
def play(args, screen=None):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    is_track = "track" in args.task
    velocity_mode = not getattr(env_cfg.env, "goal_command", True)
    if args.teleop and args.keyboard:
        raise ValueError("Choose either --teleop or --keyboard")
    if args.keyboard and velocity_mode:
        raise ValueError("--keyboard uses legacy goal-point mode; use --teleop for velocity-command tasks")
    if args.teleop and args.num_envs not in (None, 1):
        raise ValueError("--teleop requires one robot")
    if args.teleop or args.keyboard:
        if env_cfg.env.obs_components[0] != "proprio_with_goal":
            raise ValueError("Manual control requires proprio_with_goal observations")
    if args.keyboard:
        if args.headless or is_track or args.num_envs not in (None, 1):
            raise ValueError("--keyboard requires a window, one robot and a non-track task")
        if not 0.15 <= args.keyboard_speed <= 1.0:
            raise ValueError("--keyboard_speed must be between 0.15 and 1.0 m/s")

    train_cfg.runner.resume = True
    env_cfg.env.num_envs = args.num_envs if args.num_envs is not None else (4 if is_track and not args.teleop else 1)
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.unify = False
    env_cfg.commands.heading_command = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.init_dof_pos_ratio_range = [1.0, 1.0]
    env_cfg.domain_rand.init_base_vel_range = [0.0, 0.0]
    env_cfg.viewer.debug_viz = True
    env_cfg.viewer.draw_volume_sample_points = False
    env_cfg.commands.resampling_time = int(1e16)
    if env_cfg.env.num_envs <= 64:
        env_cfg.sim.physx.max_gpu_contact_pairs = 2**17
        env_cfg.sim.physx.default_buffer_size_multiplier = 2
        if env_cfg.terrain.selected == "TerrainPerlin":
            env_cfg.terrain.num_rows = 2
            env_cfg.terrain.num_cols = 2
            env_cfg.terrain.horizontal_scale = max(float(env_cfg.terrain.horizontal_scale), 0.05)
        elif env_cfg.terrain.selected in ("TerrainRC27Bar", "TerrainRC27BarRamp"):
            env_cfg.terrain.num_cols = 2
            env_cfg.terrain.col_bar = 1
            # The ramp's 20-cells/m Perlin octave needs a matching sample grid.
            min_scale = 0.05 if env_cfg.terrain.selected == "TerrainRC27BarRamp" else 0.1
            env_cfg.terrain.horizontal_scale = max(float(env_cfg.terrain.horizontal_scale), min_scale)
            if hasattr(train_cfg, "estimator") and hasattr(train_cfg.estimator, "col_class"):
                train_cfg.estimator.col_class = [1, 1]
        elif env_cfg.terrain.selected == "TerrainRoughCurriculum":
            env_cfg.terrain.horizontal_scale = max(float(env_cfg.terrain.horizontal_scale), 0.05)
        elif env_cfg.terrain.selected in ("TerrainStumbleMix", "TerrainStumbleMixRC27"):
            env_cfg.terrain.horizontal_scale = max(float(env_cfg.terrain.horizontal_scale), 0.05)

    if is_track:
        env_len = env_cfg.terrain.terrain_length
        env_cfg.env.episode_length_s = int(1e16)
        env_cfg.domain_rand.init_base_rot_range = dict(roll=[0, 0], pitch=[0, 0], yaw=[np.pi / 2, np.pi / 2])
        env_cfg.domain_rand.init_base_pos_range = dict(x=[0, 0], y=[-env_len / 2 + 1.5, -env_len / 2 + 1.5])
    else:
        env_cfg.domain_rand.init_base_rot_range = dict(roll=[0, 0], pitch=[0, 0], yaw=[0.0, 0.0])

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    if args.keyboard or args.teleop:
        # Overrides termination only for this playback instance.
        def manual_reset_only():
            env.time_out_buf.zero_()
            env.reset_buf.zero_()

        env.check_termination = manual_reset_only
    if args.row is not None and not is_track:
        row = int(np.clip(args.row, 0, env.max_terrain_level - 1))
        env.terrain_levels[:] = row
        env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
    if args.col is not None and not is_track:
        col = int(np.clip(args.col, 0, env_cfg.terrain.num_cols - 1))
        env.terrain_types[:] = col
        env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]

    env.reset()
    obs = env.get_observations()
    keyboard = KeyboardGoal(args.keyboard_speed, obs) if args.keyboard else None

    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env, name=args.task, args=args, train_cfg=train_cfg, save_cfg=False
    )
    policy = ppo_runner.alg.act_play
    agent_model = ppo_runner.alg.actor_critic
    estimator_model = ppo_runner.alg.estimator
    still_thresh = float(getattr(env_cfg.commands, "still_threshold", 0.08))
    terminal = TerminalTeleop(screen, velocity_mode=velocity_mode, still_threshold=still_thresh) if args.teleop else None
    if terminal:
        agent_model.eval()
        estimator_model.eval()
        compute_torques = env._compute_torques

        def preview_torques(actions):
            fraction = terminal.gain_fraction
            if fraction == 1.0:
                return compute_torques(actions)
            gains = env.p_gains
            env.p_gains = gains * fraction
            try:
                return compute_torques(actions)
            finally:
                env.p_gains = gains

        env._compute_torques = preview_torques
        idle_actions = env.actions.new_zeros(env.actions.shape)

    robot_idx = int(np.clip(args.robot, 0, env.num_envs - 1))
    cam_offset = np.array([1.6, -1.8, 0.9], dtype=np.float64)
    viewer_events = []
    keyboard_directions = {}

    if env.viewer and terminal and not args.free_camera:
        pos = env.root_states[robot_idx, :3].cpu().numpy()
        env.set_camera(pos + cam_offset, pos)

    if env.viewer and not terminal:
        # BaseTask.render polls events inside env.step; queue custom events there.
        env.viewer_event_handler = viewer_events.append
        for key, name in (
            (gymapi.KEY_P, "push_robot"),
            (gymapi.KEY_R, "full_reset"),
            (gymapi.KEY_U, "full_reset"),
            (gymapi.KEY_O, "env_up"),
            (gymapi.KEY_L, "env_down"),
            (gymapi.KEY_N, "env_left"),
            (gymapi.KEY_M, "env_right"),
            (gymapi.KEY_Q, "keyboard_turn_left" if keyboard else "exit"),
        ):
            env.gym.subscribe_viewer_keyboard_event(env.viewer, key, name)
        if keyboard:
            env.gym.subscribe_viewer_keyboard_event(env.viewer, gymapi.KEY_E, "keyboard_turn_right")
            for key, name, direction in keyboard.keys:
                action = f"keyboard_{name}"
                env.gym.subscribe_viewer_keyboard_event(env.viewer, key, action)
                keyboard_directions[action] = direction
            print("Keyboard: W/S/A/D = move, Q/E = turn 45 degrees, Space = stop, R = reset, Esc = quit.")
            print("Keyboard replay: automatic resets disabled.")

    target_position = (
        np.array([env_cfg.terrain.terrain_width / 2.0, env_cfg.terrain.terrain_length - 1.0])
        if is_track else None
    )

    step = 0
    max_steps = args.max_steps if args.max_steps > 0 else 10**9
    while step < max_steps:
        if env.viewer and env.gym.query_viewer_has_closed(env.viewer):
            break
        if args.slow > 0:
            time.sleep(args.slow)

        obs = env.get_observations()
        if terminal:
            for event in terminal.poll():
                if event == "quit":
                    return
                if event == "respawn":
                    env.reset()
                    obs = env.get_observations()
                agent_model.reset()
                estimator_model.reset()
            if terminal.mode == "ready":
                # Keep the Robot at its spawn until the user requests standing.
                env.render(sync_frame_time=False)
            if time.monotonic() - terminal.last_draw >= 0.1:
                elapsed = env.episode_length_buf[0].item() * env.dt
                yaw = get_euler_xyz(env.base_quat)[2][0].item()
                terminal.draw(
                    args.task, f"model_{args.checkpoint}.pt", elapsed, math.degrees(yaw),
                    (*env.base_lin_vel[0, :2].tolist(), env.base_ang_vel[0, 2].item()),
                )
            if terminal.mode == "ready":
                time.sleep(0.02)
                continue
            if terminal.mode == "policy":
                obs = terminal.apply(obs, env.commands_scale, env=env)
        elif keyboard:
            yaw = None
            if keyboard.heading_target is not None:
                yaw = get_euler_xyz(env.base_quat)[2][0].item()
            obs = keyboard.apply(obs, env.commands_scale, yaw)
        elif is_track:
            _apply_track_guidance(env, obs, step, target_position)

        actions = idle_actions.clone() if terminal and terminal.mode != "policy" else policy(obs.detach())
        if args.zero_act_until > 0 and step < args.zero_act_until:
            actions[:] = 0.0

        obs, _, rews, dones, _ = env.step(actions.detach())
        if terminal and terminal.mode == "stand":
            terminal.stand_elapsed += env.dt
        if dones.any():
            agent_model.reset(dones)
            estimator_model.reset(dones)
            if keyboard:
                keyboard.set_direction((0, 0))

        if env.viewer:
            pos = env.root_states[robot_idx, :3].cpu().numpy()
            if not args.free_camera:
                env.set_camera(pos + cam_offset, pos)
            if keyboard is None and terminal is None and not is_track and env_cfg.env.goal_command:
                env._draw_goal_vis()
            pending_events = viewer_events[:]
            viewer_events.clear()
            for ui_event in pending_events:
                if ui_event.value <= 0:
                    continue
                if ui_event.action in keyboard_directions:
                    keyboard.set_direction(keyboard_directions[ui_event.action])
                    print(f"Keyboard goal: {ui_event.action.split('_', 1)[1]}")
                elif ui_event.action in ("keyboard_turn_left", "keyboard_turn_right"):
                    yaw = get_euler_xyz(env.base_quat)[2][0].item()
                    direction = 1 if ui_event.action == "keyboard_turn_left" else -1
                    keyboard.turn(yaw, direction)
                    print(f"Keyboard heading: {math.degrees(yaw):.1f} -> "
                          f"{math.degrees(keyboard.heading_target) % 360:.1f} deg")
                elif ui_event.action == "exit":
                    return
                elif ui_event.action == "push_robot":
                    env._push_robots()
                elif ui_event.action == "full_reset":
                    if keyboard:
                        keyboard.set_direction((0, 0))
                    agent_model.reset()
                    estimator_model.reset()
                    env.reset()
                elif ui_event.action == "env_up" and not is_track:
                    env.terrain_levels = torch.clamp(env.terrain_levels + 1, 0, env.max_terrain_level - 1)
                    env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
                    print(f"Terrain level -> L{int(env.terrain_levels[robot_idx].item())}")
                elif ui_event.action == "env_down" and not is_track:
                    env.terrain_levels = torch.clamp(env.terrain_levels - 1, 0, env.max_terrain_level - 1)
                    env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
                    print(f"Terrain level -> L{int(env.terrain_levels[robot_idx].item())}")
                elif ui_event.action == "env_left" and not is_track:
                    env.terrain_types = torch.clamp(env.terrain_types + 1, 0, env_cfg.terrain.num_cols - 1)
                    env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
                elif ui_event.action == "env_right" and not is_track:
                    env.terrain_types = torch.clamp(env.terrain_types - 1, 0, env_cfg.terrain.num_cols - 1)
                    env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]

        if step % 100 == 0 and terminal is None:
            v = env.base_lin_vel[robot_idx].cpu().numpy()
            z = float(env.base_height[robot_idx, 0].item())
            tau = float(env.torques[robot_idx].abs().max().item())
            extra = f"L{int(env.terrain_levels[robot_idx].item())}" if not is_track else f"y={env.root_states[robot_idx, 1].item():.2f}m"
            if keyboard:
                yaw = get_euler_xyz(env.base_quat)[2][0].item()
                elapsed = env.episode_length_buf[0].item() * env.dt
                extra += f" | yaw={math.degrees(yaw):.1f}° | time={elapsed:.1f}s"
            print(f"[step {step:5d}] {extra} | z={z:.3f}m | v=({v[0]:+.2f},{v[1]:+.2f}) m/s | max|tau|={tau:.1f} Nm")

        step += 1


if __name__ == "__main__":
    args = get_args([
        dict(name="--robot", type=int, default=0, help="Robot index to track with camera/logs"),
        dict(name="--row", type=int, default=None, help="Initial terrain row (0..9 for RC27 L0..L9)"),
        dict(name="--col", type=int, default=None, help="Initial terrain col"),
        dict(name="--slow", type=float, default=0.0, help="Sleep seconds per step"),
        dict(name="--zero_act_until", type=int, default=0, help="Force zero action for initial N steps"),
        dict(name="--free_camera", action="store_true", default=False, help="Do not auto-follow robot"),
        dict(name="--keyboard", action="store_true", default=False, help="W/S/A/D goal control in the viewer"),
        dict(name="--teleop", action="store_true", default=False, help="MJLab-style keyboard console in the terminal"),
        dict(name="--keyboard_speed", type=float, default=0.5, help="Nominal keyboard movement speed (m/s)"),
        dict(name="--max_steps", type=int, default=0, help="Stop after N steps (0 = infinite)"),
    ])
    if args.teleop:
        curses.wrapper(lambda screen: play(args, screen))
    else:
        play(args)
