"""SDog2 stage 1 on the original A1 mixed ground with RC27 tubes."""

import os
from pathlib import Path

from ..a1.a1_mix_goal_stage1_config import A1MixStage1GoalCfg
from .sdog2_rc27_bar_stage1_config import SDog2RC27BarStage1Cfg, SDog2RC27BarStage1CfgPPO


class SDog2RC27MixStage1Cfg(SDog2RC27BarStage1Cfg):
    class terrain(A1MixStage1GoalCfg.terrain):
        selected = "TerrainStumbleMixRC27"
        rc27_obstacle_dir = os.environ.get(
            "RRW_RC27_OBSTACLE_DIR",
            str(Path.home() / "3D" / "RC27_barrier_MJCF" / "obstacles"),
        )


_TERRAIN = SDog2RC27MixStage1Cfg.terrain


class SDog2RC27MixStage1CfgPPO(SDog2RC27BarStage1CfgPPO):
    class runner(SDog2RC27BarStage1CfgPPO.runner):
        experiment_name = "rrw_sdog2_rc27mix"
        run_name = "rc27mix_stage1"

    class estimator(SDog2RC27BarStage1CfgPPO.estimator):
        col_class = [
            _TERRAIN.col_bar,
            _TERRAIN.col_pit,
            _TERRAIN.col_pole,
            _TERRAIN.num_cols - _TERRAIN.col_bar - _TERRAIN.col_pit - _TERRAIN.col_pole,
        ]
