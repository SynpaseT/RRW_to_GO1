"""Phase 4: Blind evaluation track with RC27 round-tube barriers (mirrors A1BarTrackCfg layout)."""

from legged_gym.envs.sdog2.sdog2_rc27_bar_stage2_config import (
    SDog2RC27BarStage2Cfg,
    SDog2RC27BarStage2CfgPPO,
)


class SDog2RC27BarTrackCfg(SDog2RC27BarStage2Cfg):
    class terrain(SDog2RC27BarStage2Cfg.terrain):
        num_rows = 1
        num_cols = 1
        single_terrain = True  # Pure RC27 bar track (10 bars along 60 m)
        num_bars = 10
        # Default: L0..L9 progression; override to [6]*10 for pure L6 (200 mm) anchor benchmark
        bar_levels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        terrain_length = 60.0
        terrain_width = 5.0
        horizontal_scale = 0.1
        selected = "TerrainRC27BarTrack"
        rc27_obstacle_dir = "/home/taker/3D/RC27_barrier_MJCF/obstacles"
        bar_cylinder_segments = 16
        include_corner_posts = True
        unify = False
        curriculum = False
        measure_heights = True
        slope_treshold = 2.0


class SDog2RC27BarTrackCfgPPO(SDog2RC27BarStage2CfgPPO):
    class runner(SDog2RC27BarStage2CfgPPO.runner):
        run_name = "SDog2RC27BarTrack"
        resume = True
        load_run = ""
        max_iterations = 40000

    class estimator(SDog2RC27BarStage2CfgPPO.estimator):
        train_with_estimated_states = True
        train_together = True
        ppo_train_together = True
        estimator_decay = 0.0
        decay_start_step = 0
        estimator_loss_coeff = 0.0
        class_loss_coeff = 0.0
