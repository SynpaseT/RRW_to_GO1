"""Velocity-command RRW environment for SDog2 (Rough + RC27 +/-60 deg bar crossing).

Preserves the exact 49-dim proprioceptive + 1-dim friction + 17-dim stumble_state
layout and dual-LSTM architecture of RRW while replacing goal-chasing with clean
body-frame 3-DOF twist control (vx, vy, wz):
- obs[:, 9:12] = [vx_cmd, vy_cmd, wz_cmd] * commands_scale (never delayed)
- obs[:, 48]   = is_moving flag (1.0 when moving, 0.0 when still; never delayed)
"""

import math
import torch
from isaacgym import gymtorch
from isaacgym.torch_utils import quat_from_euler_xyz, torch_rand_float

from .sdog2_env import SDog2FieldNoisy


class SDog2VelEnv(SDog2FieldNoisy):
    """Omnidirectional velocity-tracking + tactile RC27 bar-crossing environment."""

    def _init_buffers(self):
        super()._init_buffers()

        # Compatibility buffers for base _get_proprio_with_goal_obs (49 dims)
        self.commands = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        # Base LeggedRobot scales cmd[2] by obs_scales.ang_vel (0.25), making yaw commands 8x
        # weaker than vx/vy (2.0). Use [2.0, 2.0, 1.0] so yaw commands have clear LSTM visibility.
        self.commands_scale = torch.tensor(
            [float(self.obs_scales.lin_vel), float(self.obs_scales.lin_vel), 1.0],
            dtype=torch.float,
            device=self.device,
        )
        if not hasattr(self, "delta_goal"):
            self.delta_goal = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        if not hasattr(self, "time_info"):
            self.time_info = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device)
        if not hasattr(self, "start_time"):
            self.start_time = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        self.is_still_cmd = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.amp_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.stand_prev_contact = torch.zeros_like(self.last_contacts)
        self.stand_contact = torch.zeros_like(self.last_contacts)
        self.prev_last_actions = torch.zeros_like(self.last_actions)
        self.action_step_age = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.raw_prev_contact = torch.zeros_like(self.last_contacts)
        self.raw_air_time = torch.zeros_like(self.feet_air_time)
        self.raw_stance_time = torch.zeros_like(self.feet_air_time)
        self.step_short_phase_penalty = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        self.vel_resample_timer = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        resample_range = getattr(self.cfg.commands, "resampling_time_range", (4.0, 6.0))
        self.vel_resample_period = torch_rand_float(
            resample_range[0], resample_range[1], (self.num_envs, 1), device=self.device
        ).squeeze(1)

        # Per-episode tracking metrics for rough terrain curriculum & logging
        self.ep_lin_vel_track_sum = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.ep_ang_vel_track_sum = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.ep_move_steps = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.ep_lin_vel_err_sum = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.ep_ang_vel_err_sum = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        # Terrain column metadata
        col_bar = int(getattr(self.terrain, "col_bar", 0)) if hasattr(self, "terrain") else 0
        self.col_bar = col_bar
        self.has_bar_ramp = (
            hasattr(self, "terrain")
            and hasattr(self.terrain, "ring_half_sides")
            and col_bar > 0
        )
        if self.has_bar_ramp:
            self.ring_half_sides_t = torch.tensor(
                self.terrain.ring_half_sides, dtype=torch.float, device=self.device
            )
            self.bar_top_heights_t = torch.tensor(
                self.terrain.bar_top_heights, dtype=torch.float, device=self.device
            )
        else:
            self.ring_half_sides_t = None
            self.bar_top_heights_t = None

        col_kinds = getattr(self.terrain, "col_kinds", None) if hasattr(self, "terrain") else None
        if col_kinds is not None:
            flat_cols = [i for i, k in enumerate(col_kinds) if k == "flat_noise"]
            self.is_flat_col_lut = torch.zeros(len(col_kinds), dtype=torch.bool, device=self.device)
            for idx in flat_cols:
                self.is_flat_col_lut[idx] = True
        else:
            self.is_flat_col_lut = None

        self.is_bar_env = self.terrain_types < self.col_bar

        # Bar-column episode tracking (privilege-only for training rewards & curriculum)
        self.bar_normals_lut = torch.tensor(
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
            dtype=torch.float,
            device=self.device,
        )
        self.bar_bearings_lut = torch.tensor(
            [0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi],
            dtype=torch.float,
            device=self.device,
        )
        self.bar_side = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.bar_normal = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device)
        self.bar_normal[:, 0] = 1.0
        self.bar_line_coord = torch.full((self.num_envs,), 1.5, dtype=torch.float, device=self.device)
        self.bar_pre_align_time = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.bar_pre_align_done = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.bar_best_progress = torch.full((self.num_envs,), -1.0, dtype=torch.float, device=self.device)
        self.bar_feet_crossed = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device)
        self.bar_all_crossed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.bar_post_cross_handled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.bar_recover_timer = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.bar_stalled_time = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.bar_step_progress_gain = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.bar_step_feet_bonus = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.bar_step_clear_bonus = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.bar_episode_time = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self._last_lin_vel_err = torch.tensor(0.0, device=self.device)
        self._last_ang_vel_err = torch.tensor(0.0, device=self.device)
        self._last_bar_cross_rate = torch.tensor(0.0, device=self.device)
        self._last_bar_feet_mean = torch.tensor(0.0, device=self.device)
        self._last_bar_best_prog = torch.tensor(0.0, device=self.device)
        self.ep_clip_steps = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.ep_total_steps = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self._last_reward_clip_frac = torch.tensor(0.0, device=self.device)

    def _update_still_and_amp_masks(self):
        cmd_thresh = float(getattr(self.cfg.commands, "still_threshold", 0.08))
        total_cmd = self.commands[:, :2].norm(dim=1) + self.commands[:, 2].abs()
        self.is_still_cmd = total_cmd <= cmd_thresh
        self.is_bar_env = self.terrain_types < self.col_bar

        amp_max_level = int(getattr(self.cfg.rewards, "amp_max_rough_level", 2))
        if self.is_flat_col_lut is not None:
            flat_mask = self.is_flat_col_lut[self.terrain_types.clamp(0, len(self.is_flat_col_lut) - 1)]
        else:
            flat_mask = torch.zeros_like(self.is_still_cmd)

        rough_amp_ok = (~self.is_bar_env) & (flat_mask | (self.terrain_levels <= amp_max_level))
        self.amp_mask = (~self.is_still_cmd) & rough_amp_ok

    def _sample_omnidirectional_commands(self, env_ids):
        n = len(env_ids)
        if n == 0:
            return
        ranges = self.command_ranges
        vx_lo, vx_hi = ranges["lin_vel_x"]
        vy_lo, vy_hi = ranges["lin_vel_y"]
        wz_lo, wz_hi = ranges["ang_vel_yaw"]

        cmd = torch.zeros(n, 3, dtype=torch.float, device=self.device)
        u = torch.rand(n, device=self.device)

        still_p = float(getattr(self.cfg.commands, "still_prob", 0.15))
        strafe_p = float(getattr(self.cfg.commands, "pure_strafe_prob", 0.20))
        yaw_p = float(getattr(self.cfg.commands, "pure_yaw_prob", 0.20))

        # 1. Pure still: u < still_p -> zeros
        # 2. Pure lateral / pure backward: still_p <= u < still_p + strafe_p
        strafe_mask = (u >= still_p) & (u < still_p + strafe_p)
        if strafe_mask.any():
            m = int(strafe_mask.sum().item())
            sub = torch.rand(m, device=self.device)
            # 70% pure lateral strafe (vx=0, wz=0), 30% pure backward (vy=0, wz=0)
            lat = sub < 0.70
            vy = torch_rand_float(vy_lo, vy_hi, (m, 1), device=self.device).squeeze(1)
            # Push away from deadzone so lateral samples are genuinely moving
            vy = torch.where(vy.abs() < 0.12, torch.sign(vy + 1e-4) * 0.18, vy)
            vx_back = torch_rand_float(vx_lo, -0.15, (m, 1), device=self.device).squeeze(1)
            sub_cmd = torch.zeros(m, 3, dtype=torch.float, device=self.device)
            sub_cmd[:, 1] = torch.where(lat, vy, torch.zeros_like(vy))
            sub_cmd[:, 0] = torch.where(lat, torch.zeros_like(vx_back), vx_back)
            cmd[strafe_mask] = sub_cmd

        # 3. Pure centered yaw spin: still_p + strafe_p <= u < still_p + strafe_p + yaw_p
        yaw_mask = (u >= still_p + strafe_p) & (u < still_p + strafe_p + yaw_p)
        if yaw_mask.any():
            m = int(yaw_mask.sum().item())
            wz = torch_rand_float(wz_lo, wz_hi, (m, 1), device=self.device).squeeze(1)
            wz = torch.where(wz.abs() < 0.18, torch.sign(wz + 1e-4) * 0.25, wz)
            sub_cmd = torch.zeros(m, 3, dtype=torch.float, device=self.device)
            sub_cmd[:, 2] = wz
            cmd[yaw_mask] = sub_cmd

        # 4. General omnidirectional twist
        gen_mask = u >= (still_p + strafe_p + yaw_p)
        if gen_mask.any():
            m = int(gen_mask.sum().item())
            sub_cmd = torch.zeros(m, 3, dtype=torch.float, device=self.device)
            sub_cmd[:, 0] = torch_rand_float(vx_lo, vx_hi, (m, 1), device=self.device).squeeze(1)
            sub_cmd[:, 1] = torch_rand_float(vy_lo, vy_hi, (m, 1), device=self.device).squeeze(1)
            sub_cmd[:, 2] = torch_rand_float(wz_lo, wz_hi, (m, 1), device=self.device).squeeze(1)
            # Zero out tiny near-zero commands to keep still/moving boundary clean
            tiny = (sub_cmd[:, :2].norm(dim=1) + sub_cmd[:, 2].abs()) < 0.12
            sub_cmd[tiny] = 0.0
            cmd[gen_mask] = sub_cmd

        self.commands[env_ids] = cmd

    def _sample_bar_crossing_commands(self, bar_ids):
        """Sample forward/oblique crossing commands for bar-column environments."""
        n = len(bar_ids)
        if n == 0:
            return
        vx_lo, vx_hi = getattr(self.cfg.commands, "bar_vx_range", (0.30, 0.65))
        vy_max = float(getattr(self.cfg.commands, "bar_vy_max", 0.12))

        cmd = torch.zeros(n, 3, dtype=torch.float, device=self.device)
        cmd[:, 0] = torch_rand_float(vx_lo, vx_hi, (n, 1), device=self.device).squeeze(1)
        # 25% include mild lateral drift while keeping oblique crossing direction forward
        add_vy = torch.rand(n, device=self.device) < 0.25
        vy = torch_rand_float(-vy_max, vy_max, (n, 1), device=self.device).squeeze(1)
        cmd[:, 1] = torch.where(add_vy, vy, torch.zeros_like(vy))
        self.commands[bar_ids] = cmd

    def _sample_velocity_commands(self, env_ids, is_reset=False):
        if len(env_ids) == 0:
            return
        self.is_bar_env = self.terrain_types < self.col_bar
        bar_mask = self.is_bar_env[env_ids] if self.has_bar_ramp else torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
        bar_ids = env_ids[bar_mask]
        rough_ids = env_ids[~bar_mask]

        if len(rough_ids) > 0:
            self._sample_omnidirectional_commands(rough_ids)

        if len(bar_ids) > 0:
            if is_reset:
                pre_align_prob = float(getattr(self.cfg.commands, "bar_pre_align_prob", 0.20))
                do_pre = torch.rand(len(bar_ids), device=self.device) < pre_align_prob
                pre_ids = bar_ids[do_pre]
                direct_ids = bar_ids[~do_pre]

                if len(direct_ids) > 0:
                    self.bar_pre_align_done[direct_ids] = True
                    self.bar_pre_align_time[direct_ids] = 0.0
                    self._sample_bar_crossing_commands(direct_ids)

                if len(pre_ids) > 0:
                    self.bar_pre_align_done[pre_ids] = False
                    self.bar_pre_align_time[pre_ids] = torch_rand_float(
                        0.8, 1.6, (len(pre_ids), 1), device=self.device
                    ).squeeze(1)
                    # Mild pre-alignment maneuver (still / slow lateral / slow yaw) before crossing
                    m = len(pre_ids)
                    sub = torch.rand(m, device=self.device)
                    cmd = torch.zeros(m, 3, dtype=torch.float, device=self.device)
                    lat = (sub >= 0.35) & (sub < 0.70)
                    yaw = sub >= 0.70
                    if lat.any():
                        cmd[lat, 1] = torch_rand_float(-0.22, 0.22, (int(lat.sum().item()), 1), device=self.device).squeeze(1)
                    if yaw.any():
                        cmd[yaw, 2] = torch_rand_float(-0.35, 0.35, (int(yaw.sum().item()), 1), device=self.device).squeeze(1)
                    self.commands[pre_ids] = cmd
            else:
                self._sample_bar_crossing_commands(bar_ids)

        resample_range = getattr(self.cfg.commands, "resampling_time_range", (4.0, 6.0))
        self.vel_resample_timer[env_ids] = 0.0
        self.vel_resample_period[env_ids] = torch_rand_float(
            resample_range[0], resample_range[1], (len(env_ids), 1), device=self.device
        ).squeeze(1)
        self._update_still_and_amp_masks()

    def _reset_root_states(self, env_ids):
        super()._reset_root_states(env_ids)
        if not self.has_bar_ramp or len(env_ids) == 0:
            return

        self.is_bar_env = self.terrain_types < self.col_bar
        bar_mask = self.is_bar_env[env_ids]
        bar_ids = env_ids[bar_mask]
        if len(bar_ids) == 0:
            return

        n = len(bar_ids)
        side = torch.randint(0, 4, (n,), device=self.device)
        normal = self.bar_normals_lut[side]
        tangent = torch.stack((-normal[:, 1], normal[:, 0]), dim=1)
        bearing = self.bar_bearings_lut[side]

        half = self.ring_half_sides_t[self.terrain_levels[bar_ids], self.terrain_types[bar_ids]]
        max_dist = (half - 0.35).clamp(min=0.65, max=1.20)
        dist = 0.55 + torch.rand(n, device=self.device) * (max_dist - 0.55)
        lat_limit = (half - 0.55).clamp(min=0.10)
        lat = (torch.rand(n, device=self.device) * 2.0 - 1.0) * lat_limit

        max_oblique = math.radians(float(getattr(self.cfg.commands, "bar_max_oblique_deg", 60.0)))
        delta_yaw = (torch.rand(n, device=self.device) * 2.0 - 1.0) * max_oblique
        yaw = bearing + delta_yaw

        origins = self.env_origins[bar_ids]
        self.root_states[bar_ids] = self.base_init_state
        self.root_states[bar_ids, :2] = origins[:, :2] + normal * (half - dist).unsqueeze(1) + tangent * lat.unsqueeze(1)
        self.root_states[bar_ids, 2] = origins[:, 2] + self.base_init_state[2]

        zeros = torch.zeros_like(yaw)
        self.root_states[bar_ids, 3:7] = quat_from_euler_xyz(zeros, zeros, yaw)
        self.root_states[bar_ids, 7:13] = 0.0

        env_ids_int32 = (bar_ids * (self.all_root_states.shape[0] // self.num_envs)).to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.all_root_states),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

        self.bar_side[bar_ids] = side
        self.bar_normal[bar_ids] = normal
        self.bar_line_coord[bar_ids] = half
        self.bar_best_progress[bar_ids] = -dist

    def _reset_buffers(self, env_ids):
        super()._reset_buffers(env_ids)
        self.stand_prev_contact[env_ids] = False
        self.stand_contact[env_ids] = False
        self.prev_last_actions[env_ids] = 0.0
        self.action_step_age[env_ids] = 0
        self.raw_prev_contact[env_ids] = False
        self.raw_air_time[env_ids] = 0.0
        self.raw_stance_time[env_ids] = 0.0
        self.step_short_phase_penalty[env_ids] = 0.0
        self.ep_lin_vel_track_sum[env_ids] = 0.0
        self.ep_ang_vel_track_sum[env_ids] = 0.0
        self.ep_move_steps[env_ids] = 0.0
        self.ep_lin_vel_err_sum[env_ids] = 0.0
        self.ep_ang_vel_err_sum[env_ids] = 0.0

        self.bar_feet_crossed[env_ids] = False
        self.bar_all_crossed[env_ids] = False
        self.bar_post_cross_handled[env_ids] = False
        self.bar_recover_timer[env_ids] = 0.0
        self.bar_stalled_time[env_ids] = 0.0
        self.bar_step_progress_gain[env_ids] = 0.0
        self.bar_step_feet_bonus[env_ids] = 0.0
        self.bar_step_clear_bonus[env_ids] = 0.0
        self.bar_episode_time[env_ids] = 0.0
        self.ep_clip_steps[env_ids] = 0.0
        self.ep_total_steps[env_ids] = 0.0

        self._sample_velocity_commands(env_ids, is_reset=True)

    def _update_bar_crossing_state(self):
        self.bar_step_progress_gain.zero_()
        self.bar_step_feet_bonus.zero_()
        self.bar_step_clear_bonus.zero_()
        if not self.has_bar_ramp:
            return

        bar_mask = self.is_bar_env
        if not bar_mask.any():
            return

        # Advance timer only; actual pre_align -> crossing command switch happens
        # in compute_observations() AFTER compute_reward() settles this step.
        self.bar_episode_time += self.dt

        rel_base_xy = self.root_states[:, :2] - self.env_origins[:, :2]
        signed_base = (rel_base_xy * self.bar_normal).sum(dim=1) - self.bar_line_coord

        feet_pos = self.all_rigid_body_states.view(self.num_envs, -1, 13)[:, self.feet_indices, :3]
        rel_feet_xy = feet_pos[:, :, :2] - self.env_origins[:, None, :2]
        signed_feet = (rel_feet_xy * self.bar_normal[:, None, :]).sum(dim=2) - self.bar_line_coord[:, None]
        foot_contact = self.contact_forces[:, self.feet_indices, 2] > 1.0

        # Active bar crossing envs (moving, not yet crossed)
        active = bar_mask & self.bar_pre_align_done & (~self.is_still_cmd) & (~self.bar_all_crossed)

        # 1. Bounded progress reward along outward bar normal (prevents farming)
        progress_clamped = signed_base.clamp(min=-1.20, max=0.45)
        gain = (progress_clamped - self.bar_best_progress).clamp(min=0.0)
        self.bar_best_progress = torch.where(active, torch.maximum(self.bar_best_progress, progress_clamped), self.bar_best_progress)
        self.bar_step_progress_gain = torch.where(active, gain, torch.zeros_like(gain))

        # 2. Per-foot clean crossing milestone (landed past bar line + 8 cm)
        newly_crossed_feet = active[:, None] & (~self.bar_feet_crossed) & (signed_feet >= 0.08) & foot_contact
        self.bar_feet_crossed |= newly_crossed_feet
        self.bar_step_feet_bonus = newly_crossed_feet.float().sum(dim=1)

        # 3. Full 4-foot crossing completion milestone
        newly_all_crossed = active & self.bar_feet_crossed.all(dim=1) & (signed_base >= 0.22)
        self.bar_all_crossed |= newly_all_crossed
        self.bar_step_clear_bonus = newly_all_crossed.float()

        # 4. Bar-hit / stall detection to soften track_lin_vel during tactile recovery
        near_bar = active & (signed_base > -0.65) & (signed_base < 0.45)
        calf_hit = (self.contact_forces[:, self.calf_indices, :].norm(dim=-1) > 8.0).any(dim=1)
        foot_horiz_hit = (self.contact_forces[:, self.feet_indices, :2].norm(dim=-1) > 15.0).any(dim=1)

        normal_vel = (self.root_states[:, 7:9] * self.bar_normal).sum(dim=1)
        slow_near = near_bar & (normal_vel < 0.12)
        self.bar_stalled_time = torch.where(slow_near, self.bar_stalled_time + self.dt, torch.zeros_like(self.bar_stalled_time))

        trigger = near_bar & (calf_hit | foot_horiz_hit | (self.bar_stalled_time >= 0.25))
        recover_window = float(getattr(self.cfg.rewards, "bar_recover_window_s", 1.2))
        self.bar_recover_timer = torch.where(
            trigger,
            torch.full_like(self.bar_recover_timer, recover_window),
            (self.bar_recover_timer - self.dt).clamp(min=0.0),
        )
        self.bar_recover_timer = torch.where(bar_mask & (~self.bar_all_crossed), self.bar_recover_timer, torch.zeros_like(self.bar_recover_timer))

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()

        # Advance resample timer only; keep the current command active until
        # compute_reward(), curriculum stats, and resets finish this step.
        self.vel_resample_timer += self.dt
        self.action_step_age += 1

        # Contact filter for still-standing rewards
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        self.stand_contact = contact | self.stand_prev_contact
        self.stand_prev_contact = contact

        # Unfiltered phase-duration tracking (eliminates 1-frame OR blindspot for micro-steps)
        min_phase = float(getattr(self.cfg.rewards, "min_phase_duration_s", 0.18))
        just_landed = (~self.raw_prev_contact) & contact & (self.raw_air_time > 0.0)
        just_lifted = self.raw_prev_contact & (~contact) & (self.raw_stance_time > 0.0)
        short_air = ((min_phase - self.raw_air_time) / max(min_phase, 1e-3)).clamp(0.0, 1.0) * just_landed.float()
        short_stance = ((min_phase - self.raw_stance_time) / max(min_phase, 1e-3)).clamp(0.0, 1.0) * just_lifted.float()
        self.step_short_phase_penalty = (short_air + short_stance).sum(dim=1)
        self.raw_air_time = torch.where(contact, torch.zeros_like(self.raw_air_time), self.raw_air_time + self.dt)
        self.raw_stance_time = torch.where(contact, self.raw_stance_time + self.dt, torch.zeros_like(self.raw_stance_time))
        self.raw_prev_contact = contact

        self._update_still_and_amp_masks()
        self._update_bar_crossing_state()

        # Accumulate velocity tracking metrics for rough curriculum & diagnostics
        moving = (~self.is_still_cmd).float()
        lin_err = (self.commands[:, :2] - self.base_lin_vel[:, :2]).square().sum(dim=1)
        ang_err = (self.commands[:, 2] - self.base_ang_vel[:, 2]).square()
        lin_std = float(getattr(self.cfg.rewards, "lin_vel_std", 0.45))
        ang_std = float(getattr(self.cfg.rewards, "ang_vel_std", 0.55))
        self.ep_lin_vel_track_sum += torch.exp(-lin_err / (lin_std ** 2)) * moving
        self.ep_ang_vel_track_sum += torch.exp(-ang_err / (ang_std ** 2)) * moving
        self.ep_lin_vel_err_sum += lin_err.sqrt() * moving
        self.ep_ang_vel_err_sum += ang_err.sqrt() * moving
        self.ep_move_steps += moving

    def compute_reward(self):
        self.rew_buf[:] = 0.0
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        self.ep_total_steps += 1.0
        if self.cfg.rewards.only_positive_rewards:
            self.ep_clip_steps += (self.rew_buf < 0.0).float()
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.0)
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

    def check_termination(self):
        super().check_termination()
        # Local ground-relative height termination (safe for stairs_down and slope_down)
        min_local_z = float(getattr(self.cfg.termination, "local_z_low", 0.13))
        local_z_fall = self.base_height.squeeze(1) < min_local_z
        self.reset_buf |= local_z_fall

    def _apply_due_command_updates(self):
        """Switch due commands after rewards/resets so next obs carries the new command."""
        if not getattr(self, "init_done", False):
            return
        self.is_bar_env = self.terrain_types < self.col_bar
        resample_mask = (~self.is_bar_env) & (self.vel_resample_timer >= self.vel_resample_period)
        resample_ids = resample_mask.nonzero(as_tuple=False).flatten()
        if len(resample_ids) > 0:
            self._sample_velocity_commands(resample_ids, is_reset=False)

        if self.has_bar_ramp:
            switch_mask = (
                self.is_bar_env
                & (~self.bar_pre_align_done)
                & (self.bar_episode_time >= self.bar_pre_align_time)
            )
            switch_ids = switch_mask.nonzero(as_tuple=False).flatten()
            if len(switch_ids) > 0:
                self.bar_pre_align_done[switch_ids] = True
                self._sample_bar_crossing_commands(switch_ids)

            post_stop_p = float(getattr(self.cfg.commands, "bar_post_cross_stop_prob", 0.0))
            if post_stop_p > 0.0:
                post_mask = self.is_bar_env & self.bar_all_crossed & (~self.bar_post_cross_handled)
                post_ids = post_mask.nonzero(as_tuple=False).flatten()
                if len(post_ids) > 0:
                    self.bar_post_cross_handled[post_ids] = True
                    do_stop = torch.rand(len(post_ids), device=self.device) < post_stop_p
                    stop_ids = post_ids[do_stop]
                    if len(stop_ids) > 0:
                        self.commands[stop_ids] = 0.0
                        self._update_still_and_amp_masks()

    def apply_velocity_command(self, obs, cmd):
        """Canonical command encoder shared by training, teleop, and replay bridges."""
        cmd_t = self.commands.new_tensor(cmd)
        self.commands[:] = cmd_t
        self._update_still_and_amp_masks()
        out = obs.clone()
        out[:, 9:12] = self.commands[:, :3] * self.commands_scale[:3]
        out[:, 48] = (~self.is_still_cmd).float()
        return out

    def compute_observations(self):
        self._apply_due_command_updates()
        self._update_still_and_amp_masks()
        self.delta_goal[:] = self.commands[:, :3]
        self.time_info[:, 1] = (~self.is_still_cmd).float()
        self.start_time[:] = 2.0  # ensure (time_info[:, 1] < start_time) is True
        super().compute_observations()

        # Guarantee command & moving flag are never stale in the delayed proprioception buffer
        cmd_scaled = self.commands[:, :3] * self.commands_scale[:3]
        moving_flag = (~self.is_still_cmd).float()
        for obs in (self.obs_buf, self.privileged_obs_buf):
            if obs is not None:
                obs[:, 9:12] = cmd_scaled
                obs[:, 48] = moving_flag
        # Save a_{t-1} into prev_last_actions before base post_physics_step overwrites last_actions with a_t
        self.prev_last_actions[:] = self.last_actions[:]

    def _get_terrain_curriculum_move(self, env_ids):
        survived = self.time_out_buf[env_ids]
        fallen = self.reset_buf[env_ids] & (~survived)

        # Rough / flat columns: promote on clean tracking without falling
        move_steps = self.ep_move_steps[env_ids]
        avg_lin = self.ep_lin_vel_track_sum[env_ids] / move_steps.clamp(min=1.0)
        avg_ang = self.ep_ang_vel_track_sum[env_ids] / move_steps.clamp(min=1.0)
        enough_move = move_steps >= 40.0

        move_up_rough = survived & enough_move & (avg_lin > 0.72) & (avg_ang > 0.72)
        move_down_rough = fallen | (enough_move & ((avg_lin < 0.42) | (avg_ang < 0.42)))

        if not self.has_bar_ramp:
            return move_up_rough, move_down_rough

        bar_mask = self.is_bar_env[env_ids]
        crossed = self.bar_all_crossed[env_ids]
        move_up_bar = crossed & (~fallen)
        move_down_bar = (~crossed) & (fallen | (self.bar_best_progress[env_ids] < -0.15))

        move_up = torch.where(bar_mask, move_up_bar, move_up_rough)
        move_down = torch.where(bar_mask, move_down_bar, move_down_rough)
        return move_up, move_down

    def _fill_extras(self, env_ids):
        super()._fill_extras(env_ids)
        if len(env_ids) == 0:
            return

        ep = self.extras["episode"]
        move_steps = self.ep_move_steps[env_ids]
        has_move = move_steps > 0.5
        if has_move.any():
            self._last_lin_vel_err = (self.ep_lin_vel_err_sum[env_ids][has_move] / move_steps[has_move]).mean()
            self._last_ang_vel_err = (self.ep_ang_vel_err_sum[env_ids][has_move] / move_steps[has_move]).mean()
        ep["lin_vel_err_m_s"] = self._last_lin_vel_err
        ep["ang_vel_err_rad_s"] = self._last_ang_vel_err
        total_steps = self.ep_total_steps[env_ids]
        has_steps = total_steps > 0.5
        if has_steps.any():
            self._last_reward_clip_frac = (self.ep_clip_steps[env_ids][has_steps] / total_steps[has_steps]).mean()
        ep["reward_clip_fraction"] = self._last_reward_clip_frac

        if self.has_bar_ramp:
            all_bar = self.terrain_types < self.col_bar
            ep["bar_terrain_level"] = (
                self.terrain_levels[all_bar].float().mean() if all_bar.any() else torch.tensor(0.0, device=self.device)
            )
            ep["rough_terrain_level"] = (
                self.terrain_levels[~all_bar].float().mean() if (~all_bar).any() else torch.tensor(0.0, device=self.device)
            )
            bar_reset = self.terrain_types[env_ids] < self.col_bar
            if bar_reset.any():
                self._last_bar_cross_rate = self.bar_all_crossed[env_ids][bar_reset].float().mean()
                self._last_bar_feet_mean = self.bar_feet_crossed[env_ids][bar_reset].float().sum(dim=1).mean()
                self._last_bar_best_prog = self.bar_best_progress[env_ids][bar_reset].mean()
            ep["bar_cross_rate"] = self._last_bar_cross_rate
            ep["bar_feet_crossed_mean"] = self._last_bar_feet_mean
            ep["bar_best_progress_m"] = self._last_bar_best_prog

    # -------------------- Rewards --------------------

    def _nose_dive_drive_gate(self):
        """Attenuate forward-drive rewards when pitching nose-down to stop rear-leg runaway pushing."""
        if not getattr(self.cfg.rewards, "nose_dive_gate_enabled", False):
            return 1.0
        start_sin = math.sin(math.radians(float(getattr(self.cfg.rewards, "nose_dive_gate_start_deg", 18.0))))
        end_sin = math.sin(math.radians(float(getattr(self.cfg.rewards, "nose_dive_gate_end_deg", 35.0))))
        # projected_gravity[:, 0] = +sin(pitch) > 0 when nose pitches downward
        frac = (self.projected_gravity[:, 0] - start_sin) / max(end_sin - start_sin, 1e-3)
        return (1.0 - frac).clamp(0.0, 1.0)

    def _reward_nose_dive_pitch(self):
        """One-sided forward nose-down pitch penalty (never penalizes nose-up climbing)."""
        start_sin = math.sin(math.radians(float(getattr(self.cfg.rewards, "nose_dive_start_deg", 15.0))))
        excess = (self.projected_gravity[:, 0] - start_sin).clamp(min=0.0)
        return excess.square()

    def _reward_track_lin_vel(self):
        std = float(getattr(self.cfg.rewards, "lin_vel_std", 0.45))
        z_w = float(getattr(self.cfg.rewards, "lin_vel_z_weight", 0.25))
        xy_err = (self.commands[:, :2] - self.base_lin_vel[:, :2]).square().sum(dim=1)
        z_err = self.base_lin_vel[:, 2].square()
        rew = torch.exp(-(xy_err + z_w * z_err) / (std ** 2))
        # On pure-yaw commands, only award full zero-drift credit if actually rotating.
        pure_yaw = (self.commands[:, :2].norm(dim=1) < 0.05) & (self.commands[:, 2].abs() > 0.15)
        yaw_gate = self._yaw_motion_gate()
        rew = torch.where(pure_yaw, rew * yaw_gate, rew)
        if self.has_bar_ramp:
            recovering = self.is_bar_env & (self.bar_recover_timer > 0.0) & (~self.bar_all_crossed)
            soft = float(getattr(self.cfg.rewards, "bar_recover_lin_vel_scale", 0.25))
            rew = rew * torch.where(recovering, torch.full_like(rew, soft), torch.ones_like(rew))
        return rew * self._nose_dive_drive_gate()

    def _reward_track_ang_vel(self):
        std = float(getattr(self.cfg.rewards, "ang_vel_std", 0.55))
        z_err = (self.commands[:, 2] - self.base_ang_vel[:, 2]).square()
        xy_err = self.base_ang_vel[:, :2].square().sum(dim=1)
        rew = torch.exp(-(z_err + 0.05 * xy_err) / (std ** 2))
        # On pure-translation commands, only award full zero-yaw credit if actually moving.
        pure_trans = (self.commands[:, :2].norm(dim=1) > 0.12) & (self.commands[:, 2].abs() < 0.05)
        lin_gate = self._linear_motion_gate()
        rew = torch.where(pure_trans, rew * lin_gate, rew)
        return rew

    def _yaw_motion_gate(self):
        return (self.base_ang_vel[:, 2].abs() / 0.20).clamp(0.0, 1.0)

    def _linear_motion_gate(self):
        return (self.base_lin_vel[:, :2].norm(dim=1) / 0.15).clamp(0.0, 1.0)

    def _reward_bar_progress(self):
        return self.bar_step_progress_gain * self._nose_dive_drive_gate()

    def _reward_bar_feet_cross(self):
        return self.bar_step_feet_bonus

    def _reward_bar_clear_bonus(self):
        return self.bar_step_clear_bonus

    def _reward_variable_hip_pos(self):
        hip_err = (self.dof_pos[:, self.hip_indices] - self.default_dof_pos[:, self.hip_indices]).square().sum(dim=1)
        still_w = float(getattr(self.cfg.rewards, "hip_still_mult", 1.0))
        move_w = float(getattr(self.cfg.rewards, "hip_move_mult", 0.15))
        return hip_err * torch.where(self.is_still_cmd, torch.full_like(hip_err, still_w), torch.full_like(hip_err, move_w))

    def _reward_foot_slip_xy(self):
        feet_states = self.all_rigid_body_states.view(self.num_envs, -1, 13)[:, self.feet_indices, :]
        vel_xy_sq = feet_states[:, :, 7:9].square().sum(dim=-1)
        return (vel_xy_sq * self.stand_contact.float()).sum(dim=1) * (~self.is_still_cmd).float()

    def _reward_base_height_local(self):
        target = float(getattr(self.cfg.rewards, "base_height_target", 0.30))
        return (self.base_height.squeeze(1) - target).square()

    def _reward_feet_air_time_l1(self):
        return super()._reward_feet_air_time_l1() * (~self.is_still_cmd).float()

    def _reward_feet_air_time_vel(self):
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.0) * contact_filt
        self.feet_air_time += self.dt
        target_air = float(getattr(self.cfg.rewards, "feet_air_time_target", 0.15))
        min_clip = float(getattr(self.cfg.rewards, "feet_air_time_min", -0.05))
        max_clip = float(getattr(self.cfg.rewards, "feet_air_time_max", 0.25))
        rew = torch.sum((self.feet_air_time - target_air).clamp(min=min_clip, max=max_clip) * first_contact, dim=1)
        self.feet_air_time *= ~contact_filt
        return rew * (~self.is_still_cmd).float()

    def _get_feet_terrain_heights(self, feet_xy):
        if self.cfg.terrain.mesh_type == "plane" or not hasattr(self, "height_samples"):
            return torch.zeros(self.num_envs, feet_xy.shape[1], dtype=torch.float, device=self.device)
        px = torch.round(feet_xy[:, :, 0] / self.terrain.cfg.horizontal_scale).long()
        py = torch.round(feet_xy[:, :, 1] / self.terrain.cfg.horizontal_scale).long()
        px = torch.clip(px, 0, self.height_samples.shape[0] - 1)
        py = torch.clip(py, 0, self.height_samples.shape[1] - 1)
        return self.height_samples[px, py].float() * self.terrain.cfg.vertical_scale

    def _reward_short_phase(self):
        """Penalize ultra-short (< min_phase_duration_s) air or stance phases during motion."""
        return self.step_short_phase_penalty * (~self.is_still_cmd).float()

    def _reward_foot_clearance(self):
        """One-sided swing foot clearance deficit penalty weighted by horizontal foot speed."""
        feet_states = self.all_rigid_body_states.view(self.num_envs, -1, 13)[:, self.feet_indices, :]
        z_ground = self._get_feet_terrain_heights(feet_states[:, :, :2])
        foot_radius = float(getattr(self.cfg.rewards, "foot_radius", 0.018))
        target_h = float(getattr(self.cfg.rewards, "foot_clearance_target", 0.055))
        clearance = (feet_states[:, :, 2] - foot_radius - z_ground).clamp(min=0.0, max=0.25)
        norm_deficit = ((target_h - clearance) / max(target_h, 1e-3)).clamp(0.0, 1.0)
        v_xy = feet_states[:, :, 7:9].norm(dim=-1).clamp(max=1.5)
        swing = (~self.stand_contact).float()
        return (norm_deficit.square() * v_xy * swing).sum(dim=1) * (~self.is_still_cmd).float()

    def _reward_action_smoothness(self):
        """Second-order action finite-difference penalty ||a_t - 2*a_{t-1} + a_{t-2}||^2."""
        valid = (self.action_step_age >= 3) & (~self.is_still_cmd)
        accel = self.actions - 2.0 * self.last_actions + self.prev_last_actions
        return accel.square().sum(dim=1) * valid.float()

    def _reward_move_progress(self):
        """Clip-free direction-aware progress reward in [0, 1] for active lin/yaw axes."""
        return (1.0 - self._reward_move_stall()) * (~self.is_still_cmd).float() * self._nose_dive_drive_gate()

    def _move_progress_active(self, lin_speed, yaw_speed):
        return lin_speed > 0.12, yaw_speed > 0.15

    def _reward_move_stall(self):
        """Continuous direction-aware progress-deficit penalty for active lin/yaw axes."""
        cmd_xy = self.commands[:, :2]
        cmd_lin_speed = cmd_xy.norm(dim=1)
        cmd_wz = self.commands[:, 2]
        cmd_yaw_speed = cmd_wz.abs()
        lin_active, yaw_active = self._move_progress_active(cmd_lin_speed, cmd_yaw_speed)
        lin_active, yaw_active = lin_active.float(), yaw_active.float()
        u_xy = cmd_xy / cmd_lin_speed.clamp(min=1e-6).unsqueeze(1)
        proj_lin = (self.base_lin_vel[:, :2] * u_xy).sum(dim=1)
        lin_target = (0.40 * cmd_lin_speed).clamp(min=0.05)
        lin_deficit = ((lin_target - proj_lin) / lin_target).clamp(0.0, 1.0)

        proj_yaw = self.base_ang_vel[:, 2] * torch.sign(cmd_wz)
        yaw_target = (0.40 * cmd_yaw_speed).clamp(min=0.06)
        yaw_deficit = ((yaw_target - proj_yaw) / yaw_target).clamp(0.0, 1.0)

        active_count = lin_active + yaw_active
        stall = (lin_active * lin_deficit + yaw_active * yaw_deficit) / active_count.clamp(min=1.0)
        if self.has_bar_ramp:
            recovering = self.is_bar_env & (self.bar_recover_timer > 0.0) & (~self.bar_all_crossed)
            stall = torch.where(recovering, torch.zeros_like(stall), stall)
        return stall

    def _reward_velocity_at_finish(self):
        lin = self.base_lin_vel[:, :2].square().sum(dim=1)
        yaw = self.base_ang_vel[:, 2].square()
        tilt = self.projected_gravity[:, :2].square().sum(dim=1)
        return (lin + 0.5 * yaw + 2.0 * tilt) * self.is_still_cmd.float()

    def _reward_stand_still_at_finish(self):
        return (self.dof_pos - self.default_dof_pos).abs().sum(dim=1) * self.is_still_cmd.float()

    def _reward_stand_feet_lift(self):
        return (~self.stand_contact).sum(dim=1).float() * self.is_still_cmd.float()

    def _reward_stand_dof_vel(self):
        return self.dof_vel.square().sum(dim=1) * self.is_still_cmd.float()

    def _reward_stand_action_rate(self):
        return (self.actions - self.last_actions).square().sum(dim=1) * self.is_still_cmd.float()

    def _reward_stand_contact_bonus(self):
        still = self.base_lin_vel[:, :2].norm(dim=1) < 0.05
        not_turning = self.base_ang_vel[:, 2].abs() < 0.10
        upright = self.projected_gravity[:, :2].norm(dim=1) < 0.10
        return (self.is_still_cmd & still & not_turning & upright & self.stand_contact.all(dim=1)).float()


class SDog2VelRoughV3Env(SDog2VelEnv):
    def _reward_move_progress(self):
        lin_active, yaw_active = self._move_progress_active(
            self.commands[:, :2].norm(dim=1), self.commands[:, 2].abs()
        )
        return super()._reward_move_progress() * (lin_active | yaw_active)
