"""Phase 2 (Stage 1): Privileged contact encoding + estimator supervision on RC27 bar rings."""

from legged_gym.envs.sdog2.sdog2_rrw_config import SDog2RRWCfg, SDog2RRWCfgPPO


class SDog2RC27BarStage1Cfg(SDog2RRWCfg):
    class terrain(SDog2RRWCfg.terrain):
        num_rows = 10  # Exact 1:1 curriculum mapping to RC27 L0..L9 (120 mm .. 250 mm)
        num_cols = 10
        selected = "TerrainRC27Bar"
        rc27_obstacle_dir = "/home/taker/3D/RC27_barrier_MJCF/obstacles"
        bar_cylinder_segments = 16
        include_corner_posts = True

        # Original RRW 8m x 8m tile & 4-bar square ring distribution; 8 bar cols + 2 flat cols
        terrain_length = 8.0
        terrain_width = 8.0
        horizontal_scale = 0.05
        col_bar = 8
        unify = True
        unify_cols = 5
        max_init_terrain_level = 1
        curriculum = True
        measure_heights = True

        min_zScale = 0.0
        max_zScale = 0.02
        pit_length = 2.0
        platform_size = 1.0
        border_width = 0.5
        slope_treshold = 2.0

    class rewards(SDog2RRWCfg.rewards):
        class scales(SDog2RRWCfg.rewards.scales):
            get_goal = 5.0
            goal_heading = 3.0
            exceed_dof_pos_limits = -0.02
            exceed_torque_limits_l1norm = -4.0

    class termination(SDog2RRWCfg.termination):
        termination_terms = [
            "roll",
            "pitch",
        ]
        timeout_at_finished = True


class SDog2RC27BarStage1CfgPPO(SDog2RRWCfgPPO):
    class policy(SDog2RRWCfgPPO.policy):
        has_scan = True if "height_measurements" in SDog2RC27BarStage1Cfg.env.obs_components else False

    class runner(SDog2RRWCfgPPO.runner):
        amp_reward_coeff = 0.1
        resume = True
        load_run = ""  # Set via --load_run or update after Phase 1 flat policy finishes
        run_name = "SDog2RC27BarStage1"
        save_interval = 2000
        max_iterations = 28000

    class estimator(SDog2RRWCfgPPO.estimator):
        train_with_estimated_states = True
        train_together = False
        ppo_train_together = False
        estimator_loss_coeff = 0.1
        class_loss_coeff = 0.1
        # 2 terrain classes: [bar_cols, flat_cols] (valid subset of 4-class stumble_classifier head)
        col_class = [
            SDog2RC27BarStage1Cfg.terrain.col_bar,
            SDog2RC27BarStage1Cfg.terrain.num_cols - SDog2RC27BarStage1Cfg.terrain.col_bar,
        ]
