"""SDog2 environment subclass for Robust Robot Walker.

Keeps RobotFieldNoisy / A1 behavior completely untouched while adding:
- RS02 speed-dependent torque envelope (physical saturation in PhysX) with raw-torque
  tracking so `exceed_torque_limits_l1norm` keeps an active gradient signal.
- Startup assertions for canonical FL/FR/RL/RR DOF ordering, 4 foot bodies, 4 calf bodies,
  and 17 stumble collision bodies.
"""

import torch
from legged_gym.envs.base.robot_field_noisy import RobotFieldNoisy

EXPECTED_SDOG2_DOFS = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]


class SDog2FieldNoisy(RobotFieldNoisy):
    """RobotFieldNoisy specialized for SDog2 RS02 actuators and asset assertions."""

    def _create_envs(self):
        ret = super()._create_envs()

        assert list(self.dof_names) == EXPECTED_SDOG2_DOFS, (
            f"SDog2 DOF order mismatch! Expected {EXPECTED_SDOG2_DOFS}, got {list(self.dof_names)}"
        )
        assert len(self.feet_indices) == 4, (
            f"Expected 4 SDog2 foot rigid bodies (check dont_collapse='true'), got {len(self.feet_indices)}"
        )

        # Cache calf body indices for diagnostics (order matches FL, FR, RL, RR).
        # Do NOT call gym.get_actor_asset() — its temporary Python handle corrupts Vulkan visual buffers on GC.
        calf_names = [f"{leg}_calf" for leg in ("FL", "FR", "RL", "RR")]
        self.calf_indices = torch.zeros(len(calf_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(calf_names):
            idx = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)
            assert idx >= 0, f"Missing SDog2 calf rigid body: {name}"
            self.calf_indices[i] = idx

        expected_stumble = self.get_obs_segment_from_components(["stumble_state"])["stumble_state"][0]
        assert len(self.collision_body_indices) == expected_stumble, (
            f"stumble_state dim mismatch: len(collision_body_indices)={len(self.collision_body_indices)} "
            f"vs expected {expected_stumble}"
        )
        return ret

    def _init_buffers(self):
        ret = super()._init_buffers()
        self.raw_torques = torch.zeros_like(self.torques)
        self.dynamic_torque_limits = self.torque_limits.unsqueeze(0).expand(self.num_envs, -1).clone()
        self.substep_raw_torques = torch.zeros_like(self.substep_torques)
        self.substep_dynamic_torque_limits = torch.zeros_like(self.substep_torques)
        return ret

    def _compute_torques(self, actions):
        if getattr(self.cfg.control, "use_rs02_torque_envelope", False):
            if hasattr(self, "motor_strength"):
                actions_scaled = self.motor_strength * self.actions_scaled_torque_clipped
            else:
                actions_scaled = self.actions_scaled_torque_clipped

            if self.cfg.control.control_type != "P":
                raise NotImplementedError("SDog2FieldNoisy RS02 envelope currently supports position PD ('P') only.")

            raw_torques = self.p_gains * (actions_scaled + self.default_dof_pos - self.dof_pos) - self.d_gains * self.dof_vel
            self.raw_torques = raw_torques

            full_spd = float(getattr(self.cfg.control, "full_torque_speed", 20.944))
            max_spd = float(getattr(self.cfg.control, "max_joint_speed", 42.935))
            frac = ((max_spd - torch.abs(self.dof_vel)) / max(max_spd - full_spd, 1e-6)).clamp(0.0, 1.0)
            self.dynamic_torque_limits = self.torque_limits.unsqueeze(0) * frac
            return torch.clamp(raw_torques, -self.dynamic_torque_limits, self.dynamic_torque_limits)

        torques = super()._compute_torques(actions)
        self.raw_torques = torques
        self.dynamic_torque_limits = self.torque_limits.unsqueeze(0).expand_as(torques)
        return torques

    def post_decimation_step(self, dec_i):
        ret = super().post_decimation_step(dec_i)
        self.substep_raw_torques[:, dec_i, :] = self.raw_torques
        self.substep_dynamic_torque_limits[:, dec_i, :] = self.dynamic_torque_limits
        return ret

    def _reward_exceed_torque_limits_l1norm(self):
        """Penalize raw PD torque commands exceeding the instantaneous RS02 torque envelope."""
        if getattr(self.cfg.control, "use_rs02_torque_envelope", False):
            exceeded = torch.abs(self.substep_raw_torques) - self.substep_dynamic_torque_limits
            exceeded = torch.clamp(exceeded, min=0.0)
            return torch.norm(exceeded, p=1, dim=-1).sum(dim=1)
        return super()._reward_exceed_torque_limits_l1norm()
