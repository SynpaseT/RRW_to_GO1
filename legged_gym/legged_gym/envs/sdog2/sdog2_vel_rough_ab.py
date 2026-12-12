import torch

from .sdog2_vel_config import (
    SDog2VelRC27Stage1Cfg,
    SDog2VelRC27Stage1CfgPPO,
    SDog2VelRoughV3Cfg,
    SDog2VelRoughV3CfgPPO,
)
from .sdog2_vel_env import SDog2VelRoughV3Env
from .turn_reference import TurnReference


class SDog2VelRoughABCfg(SDog2VelRoughV3Cfg):
    class terrain(SDog2VelRoughV3Cfg.terrain):
        freeze_levels = True

    class rewards(SDog2VelRoughV3Cfg.rewards):
        signed_motion_gates = False
        disable_yaw_amp = False
        feet_air_time_target = 0.15
        feet_air_time_min = -0.05
        feet_air_time_max = 0.25
        min_phase_duration_s = 0.18
        foot_radius = 0.018
        foot_clearance_target = 0.055
        yaw_unloaded_start_s = 0.50
        yaw_unloaded_all_turns = False
        unloaded_all_moves = False

    class commands(SDog2VelRoughV3Cfg.commands):
        curve_to_yaw = False
        curve_release_steps = 10000
        yaw_focus = False

class SDog2VelRoughABCfgPPO(SDog2VelRoughV3CfgPPO):
    class runner(SDog2VelRoughV3CfgPPO.runner):
        experiment_name = "rrw_sdog2_vel_rough_ab"
        max_iterations = 175
        save_interval = 25
        warm_start = ""


class SDog2VelRoughABEnv(SDog2VelRoughV3Env):
    def _init_buffers(self):
        super()._init_buffers()
        self.turn_reference = None
        self.yaw_support_age = None
        if getattr(self.cfg.rewards.scales, "yaw_unloaded", 0.0):
            self.yaw_support_age = torch.zeros_like(self.feet_air_time)
        if getattr(self.cfg.rewards.scales, "turn_reference", 0.0):
            self.turn_reference = TurnReference("sdog2_mpc_retargeted.npy", self.device)

    def _pure_yaw_commands(self):
        return (self.commands[:, :2].norm(dim=1) < 0.05) & (self.commands[:, 2].abs() > 0.15)

    def _yaw_guard_commands(self):
        if getattr(self.cfg.rewards, "unloaded_all_moves", False):
            return ~self.is_still_cmd
        if getattr(self.cfg.rewards, "yaw_unloaded_all_turns", False):
            return self.commands[:, 2].abs() > 0.15
        return self._pure_yaw_commands()

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        if self.yaw_support_age is not None:
            unloaded = self._yaw_guard_commands().unsqueeze(1) & ~self.stand_contact
            self.yaw_support_age.copy_(torch.where(unloaded, self.yaw_support_age + self.dt, 0.0))

    def _reset_buffers(self, env_ids):
        super()._reset_buffers(env_ids)
        if self.yaw_support_age is not None:
            self.yaw_support_age[env_ids] = 0.0

    def _reward_yaw_unloaded(self):
        start_s = float(getattr(self.cfg.rewards, "yaw_unloaded_start_s", 0.50))
        excess = ((self.yaw_support_age.amax(dim=1) - start_s) / max(start_s, 0.10)).clamp(0.0, 1.0)
        return excess * self._yaw_guard_commands()

    def _reward_turn_reference(self):
        score = torch.zeros_like(self.commands[:, 2])
        yaw_only = self._pure_yaw_commands()
        score[yaw_only] = self.turn_reference.score(
            self.last_dof_pos[yaw_only], self.dof_pos[yaw_only], self.commands[yaw_only, 2]
        )
        signed_speed = self.base_ang_vel[:, 2] * self.commands[:, 2].sign()
        return score * (1.0 + signed_speed / 0.15).clamp(0.0, 1.0)

    def _get_terrain_curriculum_move(self, env_ids):
        if not self.cfg.terrain.freeze_levels:
            return super()._get_terrain_curriculum_move(env_ids)
        unchanged = torch.zeros_like(self.reset_buf[env_ids], dtype=torch.bool)
        return unchanged, unchanged

    def _update_still_and_amp_masks(self):
        super()._update_still_and_amp_masks()
        if self.cfg.rewards.disable_yaw_amp:
            self.amp_mask &= ~self._pure_yaw_commands()

    def _yaw_motion_gate(self):
        if not self.cfg.rewards.signed_motion_gates:
            return super()._yaw_motion_gate()
        progress = self.base_ang_vel[:, 2] * self.commands[:, 2].sign()
        return (progress / 0.20).clamp(0.0, 1.0)

    def _linear_motion_gate(self):
        if not self.cfg.rewards.signed_motion_gates:
            return super()._linear_motion_gate()
        target = self.commands[:, :2]
        direction = target / target.norm(dim=1, keepdim=True).clamp_min(1e-6)
        return ((self.base_lin_vel[:, :2] * direction).sum(dim=1) / 0.15).clamp(0.0, 1.0)

    def _turn_forward_speed(self):
        if not getattr(self.cfg.commands, "curve_to_yaw", False):
            return 0.0
        progress = self.common_step_counter / self.cfg.commands.curve_release_steps
        return 0.45 * max(0.0, 1.0 - progress)

    def _reset_root_states(self, env_ids):
        if not (getattr(self.cfg.commands, "curve_to_yaw", False) or getattr(self.cfg.commands, "yaw_focus", False)):
            return super()._reset_root_states(env_ids)
        cols = self.terrain_types[env_ids]
        uphill = (cols == 0) | (cols == 4)
        bumpy = (cols == 2) | (cols == 3)
        start_off_pad = (uphill | bumpy) & (torch.rand(len(env_ids), device=self.device) < 0.35)
        rough_ids = env_ids[start_off_pad]
        origins = self.env_origins[rough_ids].clone()
        self.env_origins[rough_ids, 0] += torch.where(uphill[start_off_pad], 2.5, 1.75)
        spawn_xy = self.env_origins[rough_ids, :2] + self.base_init_state[:2]
        ix, iy = (spawn_xy / self.cfg.terrain.horizontal_scale).round().long().unbind(dim=1)
        self.env_origins[rough_ids, 2] = self.height_samples[ix, iy] * self.cfg.terrain.vertical_scale
        try:
            return super()._reset_root_states(env_ids)
        finally:
            self.env_origins[rough_ids] = origins

    def _sample_omnidirectional_commands(self, env_ids):
        draw = torch.rand((len(env_ids), 4), device=self.device)
        mode, speed, lateral, yaw = draw.unbind(dim=1)
        command = torch.zeros_like(draw[:, :3])
        boundaries = (0.10, 0.20, 0.30, 0.38, 0.46, 0.68, 0.90) if getattr(self.cfg.commands, "yaw_focus", False) else (
            0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90
        )
        masks = [(mode >= low) & (mode < high) for low, high in zip(boundaries, boundaries[1:])]
        forward, backward, left, right, turn_left, turn_right = masks
        command[forward, 0] = 0.25 + 0.25 * speed[forward]
        command[backward, 0] = -0.25 - 0.15 * speed[backward]
        command[left, 1] = 0.15 + 0.15 * speed[left]
        command[right, 1] = -0.15 - 0.15 * speed[right]
        command[turn_left, 2] = 0.25 + 0.35 * speed[turn_left]
        command[turn_right, 2] = -0.25 - 0.35 * speed[turn_right]
        command[(turn_left | turn_right) & (lateral >= 0.25), 0] = self._turn_forward_speed()
        mixed = mode >= 0.90
        command[mixed, 0] = 0.8 * (speed[mixed] - 0.5)
        command[mixed, 1] = 0.6 * (lateral[mixed] - 0.5)
        command[mixed, 2] = yaw[mixed] - 0.5
        self.commands[env_ids] = command


class SDog2VelRC27GatedCfg(SDog2VelRC27Stage1Cfg):
    class terrain(SDog2VelRC27Stage1Cfg.terrain):
        freeze_levels = False
        rough_col_kinds = ("slope_up", "bumpy", "stairs_up")

    class rewards(SDog2VelRC27Stage1Cfg.rewards):
        signed_motion_gates = True
        disable_yaw_amp = False


class SDog2VelRC27GatedCfgPPO(SDog2VelRC27Stage1CfgPPO):
    class runner(SDog2VelRC27Stage1CfgPPO.runner):
        resume = False
        reset_std_on_load = None
        experiment_name = "rrw_sdog2_vel_rc27_gated"
        warm_start = ""
