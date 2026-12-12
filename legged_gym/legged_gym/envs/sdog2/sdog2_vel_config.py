"""Velocity-RRW configurations for SDog2 (Phase 1 Rough -> Stage 1 GT Bar -> Stage 2 Blind Bar).

Completely standalone from existing goal-based configs (`sdog2_rrw_config`, `sdog2_idle_config`,
`sdog2_rc27_*`), which remain untouched.
"""

import os
from pathlib import Path

from .sdog2_rrw_config import SDog2RRWCfg, SDog2RRWCfgPPO


class SDog2VelRoughCfg(SDog2RRWCfg):
    """Phase 1: Direct Rough-terrain omnidirectional twist tracking + centered yaw + idle."""

    class env(SDog2RRWCfg.env):
        num_envs = 2048
        goal_command = False
        episode_length_s = 12

    class terrain(SDog2RRWCfg.terrain):
        mesh_type = "trimesh"
        selected = "TerrainRoughCurriculum"
        num_rows = 10
        num_cols = 10
        terrain_length = 8.0
        terrain_width = 8.0
        horizontal_scale = 0.05
        vertical_scale = 0.005
        platform_size = 2.0
        slope_treshold = 2.0
        unify = False
        curriculum = True
        max_init_terrain_level = 1
        measure_heights = True

    class commands(SDog2RRWCfg.commands):
        heading_command = False
        resampling_time = 15.0  # unused; SDog2VelEnv uses resampling_time_range
        resampling_time_range = (4.0, 6.0)
        still_threshold = 0.08
        still_prob = 0.10
        pure_strafe_prob = 0.15
        pure_yaw_prob = 0.15

        class ranges(SDog2RRWCfg.commands.ranges):
            lin_vel_x = [-0.6, 0.8]
            lin_vel_y = [-0.4, 0.4]
            ang_vel_yaw = [-0.8, 0.8]

    class domain_rand(SDog2RRWCfg.domain_rand):
        init_base_pos_range = dict(x=[-0.2, 0.2], y=[-0.2, 0.2])
        init_base_vel_range = [-0.3, 0.3]
        init_base_rot_range = dict(roll=[0, 0], pitch=[0, 0], yaw=[-3.14, 3.14])
        init_dof_pos_ratio_range = [0.85, 1.15]
        push_robots = True
        push_interval_s = 8
        max_push_vel_xy = 0.5
        max_push_vel_ang = 0.4

    class termination(SDog2RRWCfg.termination):
        # Local ground-relative height termination is handled in SDog2VelEnv.check_termination()
        termination_terms = [
            "roll",
            "pitch",
        ]
        local_z_low = 0.13
        timeout_at_finished = True

    class rewards(SDog2RRWCfg.rewards):
        only_positive_rewards = True
        soft_dof_pos_limit = 0.9
        max_contact_force = 50.0
        base_height_target = 0.30
        lin_vel_std = 0.35
        lin_vel_z_weight = 0.25
        ang_vel_std = 0.50
        hip_still_mult = 1.0
        hip_move_mult = 0.15
        amp_max_rough_level = 2

        class scales:
            # Velocity tracking (exact xy & centered yaw; dominant signal)
            track_lin_vel = 6.0
            track_ang_vel = 4.5
            move_progress = 2.5
            # Gait quality & foot slip
            foot_slip_xy = -0.15
            feet_air_time_vel = 0.8
            feet_contact_forces = -2e-3
            # Posture, smoothness, safety (calibrated to ~0.1..1.5/s, never drowning tracking)
            orientation = -0.8
            ang_vel_xy = -0.05
            base_height_local = -1.0
            variable_hip_pos = -0.35
            legs_energy_substeps = -5e-7
            exceed_dof_pos_limits = -0.02
            exceed_torque_limits_l1norm = -0.015
            dof_vel = -2e-4
            dof_acc = -2.5e-7
            action_rate = -0.01
            termination = -100.0
            # Idle-still reward set (gated by is_still_cmd)
            velocity_at_finish = -2.0
            stand_still_at_finish = -1.5
            stand_feet_lift = -1.5
            stand_dof_vel = -0.005
            stand_action_rate = -0.1
            stand_contact_bonus = 3.0


class SDog2VelRoughCfgPPO(SDog2RRWCfgPPO):
    class policy(SDog2RRWCfgPPO.policy):
        has_scan = False
        init_noise_std = 0.6

    class algorithm(SDog2RRWCfgPPO.algorithm):
        entropy_coef = 0.005
        clip_min_std = 0.06
        num_mini_batches = 8
        min_lr = 5e-5

    class runner(SDog2RRWCfgPPO.runner):
        experiment_name = "rrw_sdog2_vel_rough"
        run_name = "vel_rough"
        resume = False
        load_run = ""
        # NOTE: amp_rew in OnPolicyRunner is per-step (NOT multiplied by dt=0.02).
        # 0.04/step == 2.0/s in env reward scale (~1/3 of track_lin_vel=6.0).
        amp_reward_coeff = 0.04
        amp_still_baseline = 0.25
        save_interval = 1000
        max_iterations = 8000

    class estimator(SDog2RRWCfgPPO.estimator):
        train_with_estimated_states = True
        train_together = False
        ppo_train_together = False
        estimator_loss_coeff = 0.1
        class_loss_coeff = 0.0


class SDog2VelRoughV3Cfg(SDog2VelRoughCfg):
    class terrain(SDog2VelRoughCfg.terrain):
        col_kinds = (
            "slope_up", "slope_down", "bumpy", "bumpy", "slope_up",
            "slope_down", "stairs_up", "stairs_down", "discrete", "discrete",
        )
        replay_default_col = 0
        replay_default_row = 1


class SDog2VelRoughV3CfgPPO(SDog2VelRoughCfgPPO):
    class runner(SDog2VelRoughCfgPPO.runner):
        experiment_name = "rrw_sdog2_vel_rough_v3"
        run_name = "rough_v3"


class SDog2VelRC27Stage1Cfg(SDog2VelRoughCfg):
    """Stage 1: GT contact + 35->250 mm RC27 bar ramp (+/-60 deg oblique) + 30% Rough/Flat."""

    class env(SDog2VelRoughCfg.env):
        episode_length_s = 10

    class terrain(SDog2VelRoughCfg.terrain):
        selected = "TerrainRC27BarRamp"
        rc27_obstacle_dir = os.environ.get(
            "RRW_RC27_OBSTACLE_DIR",
            str(Path.home() / "3D" / "RC27_barrier_MJCF" / "obstacles"),
        )
        bar_cylinder_segments = 16
        include_corner_posts = True
        col_bar = 7  # 70% RC27 bar rings + 30% rough/flat anti-forgetting
        min_zScale = 0.0
        max_zScale = 0.02
        ring_half_side_range = (1.35, 1.85)
        row_bar_top_heights = [
            0.035, 0.055, 0.075, 0.095, 0.115,
            0.135, 0.155, 0.175, 0.200, 0.250,
        ]
        max_init_terrain_level = 1
        curriculum = True

    class commands(SDog2VelRoughCfg.commands):
        bar_max_oblique_deg = 60.0
        bar_vx_range = (0.30, 0.65)
        bar_vy_max = 0.12
        bar_pre_align_prob = 0.20

    class rewards(SDog2VelRoughCfg.rewards):
        bar_recover_window_s = 1.2
        bar_recover_lin_vel_scale = 0.25
        amp_max_rough_level = 3

        class scales(SDog2VelRoughCfg.rewards.scales):
            # Bounded crossing progress & milestones (bar columns only)
            bar_progress = 120.0      # per-meter gain (dt-scaled -> ~1.6m max => bounded total)
            bar_feet_cross = 90.0     # one-time per-foot clean landing past bar (4x)
            bar_clear_bonus = 220.0   # one-time full 4-foot crossing bonus
            exceed_torque_limits_l1norm = -0.03
            base_height_local = -0.6


class SDog2VelRC27Stage1CfgPPO(SDog2VelRoughCfgPPO):
    class algorithm(SDog2VelRoughCfgPPO.algorithm):
        min_lr = 1e-4

    class runner(SDog2VelRoughCfgPPO.runner):
        experiment_name = "rrw_sdog2_vel_rc27_stage1"
        run_name = "vel_rc27_stage1"
        resume = True
        load_run = ""
        reset_std_on_load = 0.45
        amp_reward_coeff = 0.02
        amp_still_baseline = 0.25
        save_interval = 1000
        max_iterations = 12000

    class estimator(SDog2VelRoughCfgPPO.estimator):
        train_with_estimated_states = True
        train_together = False
        ppo_train_together = False
        estimator_loss_coeff = 0.1
        class_loss_coeff = 0.1
        col_class = [
            SDog2VelRC27Stage1Cfg.terrain.col_bar,
            SDog2VelRC27Stage1Cfg.terrain.num_cols - SDog2VelRC27Stage1Cfg.terrain.col_bar,
        ]


class SDog2VelRC27Stage2Cfg(SDog2VelRC27Stage1Cfg):
    """Stage 2: Blind LSTM estimator annealing on RC27 bar ramp + Rough/Flat."""

    class commands(SDog2VelRC27Stage1Cfg.commands):
        still_prob = 0.25
        bar_post_cross_stop_prob = 0.35


class SDog2VelRC27Stage2CfgPPO(SDog2VelRC27Stage1CfgPPO):
    class runner(SDog2VelRC27Stage1CfgPPO.runner):
        experiment_name = "rrw_sdog2_vel_rc27_stage2"
        run_name = "vel_rc27_stage2"
        resume = True
        load_run = ""
        reset_std_on_load = 0.25
        save_interval = 1000
        max_iterations = 10000

    class estimator(SDog2VelRC27Stage1CfgPPO.estimator):
        train_with_estimated_states = True
        train_together = True
        ppo_train_together = False
        estimator_decay = 0.996
        decay_start_step = 0
        estimator_loss_coeff = 0.1
        class_loss_coeff = 0.1


class SDog2VelRC27HighBarCfg(SDog2VelRC27Stage2Cfg):
    """High-bar (160..250 mm) anti-nose-dive specialist while preserving yaw/stop/still foundations."""

    class terrain(SDog2VelRC27Stage2Cfg.terrain):
        col_bar = 6  # 60% high-bar specialist + 40% rough/flat anti-forgetting
        rough_col_kinds = ("flat_noise", "stairs_up", "discrete", "flat_noise")
        row_bar_top_heights = [
            0.160, 0.175, 0.190, 0.200, 0.205,
            0.215, 0.225, 0.235, 0.240, 0.250,
        ]
        max_init_terrain_level = 4

    class commands(SDog2VelRC27Stage2Cfg.commands):
        bar_vx_range = (0.25, 0.55)
        still_prob = 0.25
        pure_yaw_prob = 0.25
        pure_strafe_prob = 0.15
        bar_post_cross_stop_prob = 0.35

    class domain_rand(SDog2VelRC27Stage2Cfg.domain_rand):
        init_base_rot_range = dict(roll=[0, 0], pitch=[-0.05, 0.28], yaw=[-3.14, 3.14])

    class rewards(SDog2VelRC27Stage2Cfg.rewards):
        nose_dive_gate_enabled = True
        nose_dive_start_deg = 15.0
        nose_dive_gate_start_deg = 18.0
        nose_dive_gate_end_deg = 35.0

        class scales(SDog2VelRC27Stage2Cfg.rewards.scales):
            nose_dive_pitch = -12.0


class SDog2VelRC27HighBarCfgPPO(SDog2VelRC27Stage2CfgPPO):
    class runner(SDog2VelRC27Stage2CfgPPO.runner):
        experiment_name = "rrw_sdog2_vel_rc27_highbar"
        run_name = "vel_rc27_highbar"
        resume = True
        load_run = ""
        reset_std_on_load = 0.12
        save_interval = 400
        max_iterations = 1200

    class estimator(SDog2VelRC27Stage2CfgPPO.estimator):
        estimator_loss_coeff = 0.5
        class_loss_coeff = 0.1
        col_class = [
            SDog2VelRC27HighBarCfg.terrain.col_bar,
            SDog2VelRC27HighBarCfg.terrain.num_cols - SDog2VelRC27HighBarCfg.terrain.col_bar,
        ]
