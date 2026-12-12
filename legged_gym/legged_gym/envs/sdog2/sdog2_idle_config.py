"""Standing fine-tune of the SDog2 Perlin policy."""

import torch

from .sdog2_env import SDog2FieldNoisy
from .sdog2_remote_goal_config import SDog2RemoteGoalCfg, SDog2RemoteGoalCfgPPO


class SDog2IdleEnv(SDog2FieldNoisy):
    def _init_buffers(self):
        super()._init_buffers()
        self.still_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_still_cmd = torch.ones_like(self.still_episode)
        self.stand_prev_contact = torch.zeros_like(self.last_contacts)
        self.stand_contact = torch.zeros_like(self.last_contacts)

    def _init_goal_commands(self, env_ids):
        super()._init_goal_commands(env_ids)
        still = torch.rand(len(env_ids), device=self.device) < self.cfg.goal_command.still_episode_prob
        self.still_episode[env_ids] = still
        self.goal_commands[env_ids] = self.goal_commands[env_ids].masked_fill(still[:, None], 0.)

    def _reset_buffers(self, env_ids):
        super()._reset_buffers(env_ids)
        self.stand_prev_contact[env_ids] = False
        self.stand_contact[env_ids] = False

    def _update_still_command(self):
        # Use the actual goal distance; delta_goal can already have been zeroed.
        pos = self.root_states[:, :2] - self.env_origins[:, :2] - self.base_init_state[:2]
        goal_dis = (self.goal_commands[:, :2] - pos).norm(dim=1)
        self.is_still_cmd = (
            self.still_episode | (goal_dis <= 0.2) | (self.time_info[:, 1] >= self.start_time)
        )

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        self._update_still_command()
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        self.stand_contact = contact | self.stand_prev_contact
        self.stand_prev_contact = contact

    def compute_observations(self):
        # Post-reset mask also accounts for the goal and clock of the new episode.
        self._update_still_command()
        self.delta_goal.masked_fill_(self.is_still_cmd[:, None], 0.)
        super().compute_observations()
        # Remove stale goal values from the delayed proprioception buffer on hold.
        for obs in (self.obs_buf, self.privileged_obs_buf):
            if obs is not None:
                obs[:, 9:12].masked_fill_(self.is_still_cmd[:, None], 0.)
                obs[:, 48].masked_fill_(self.is_still_cmd, 0.)

    def _reward_velocity_at_finish(self):
        lin = self.base_lin_vel[:, :2].square().sum(dim=1)
        yaw = self.base_ang_vel[:, 2].square()
        return (lin + 0.5 * yaw) * self.is_still_cmd

    def _reward_stand_still_at_finish(self):
        return (self.dof_pos - self.default_dof_pos).abs().sum(dim=1) * self.is_still_cmd

    def _reward_stand_feet_lift(self):
        return (~self.stand_contact).sum(dim=1) * self.is_still_cmd

    def _reward_stand_dof_vel(self):
        return self.dof_vel.square().sum(dim=1) * self.is_still_cmd

    def _reward_stand_action_rate(self):
        return (self.actions - self.last_actions).square().sum(dim=1) * self.is_still_cmd

    def _reward_stand_contact_bonus(self):
        still = self.base_lin_vel[:, :2].norm(dim=1) < 0.05
        not_turning = self.base_ang_vel[:, 2].abs() < 0.1
        return (self.is_still_cmd & still & not_turning & self.stand_contact.all(dim=1)).float()

    def _reward_feet_air_time_l1(self):
        return super()._reward_feet_air_time_l1() * (~self.is_still_cmd)


class SDog2IdleCfg(SDog2RemoteGoalCfg):
    class sim(SDog2RemoteGoalCfg.sim):
        class physx(SDog2RemoteGoalCfg.sim.physx):
            max_gpu_contact_pairs = 2**19
            default_buffer_size_multiplier = 2

    class goal_command(SDog2RemoteGoalCfg.goal_command):
        still_episode_prob = 0.18

        class ranges(SDog2RemoteGoalCfg.goal_command.ranges):
            start_time = [0.0, 2.5]

    class rewards(SDog2RemoteGoalCfg.rewards):
        class scales(SDog2RemoteGoalCfg.rewards.scales):
            velocity_at_finish = -4.0
            stand_still_at_finish = -2.5
            stand_feet_lift = -3.0
            stand_dof_vel = -0.075
            stand_action_rate = -1.0
            stand_contact_bonus = 3.0
            action_rate = -0.015


class SDog2IdleCfgPPO(SDog2RemoteGoalCfgPPO):
    class runner(SDog2RemoteGoalCfgPPO.runner):
        experiment_name = "rrw_sdog2_idle"
        run_name = "idle_finetune"
        resume = True
        amp_reward_coeff = 0.1
        amp_still_baseline = 0.5
        max_iterations = 1500
        save_interval = 250
