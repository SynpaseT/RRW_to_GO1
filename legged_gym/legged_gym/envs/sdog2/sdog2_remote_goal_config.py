"""Phase 1: SDog2 flat-ground goal-tracking policy (mirrors A1RemoteGoalCfg)."""

from legged_gym.envs.sdog2.sdog2_rrw_config import SDog2RRWCfg, SDog2RRWCfgPPO


class SDog2RemoteGoalCfg(SDog2RRWCfg):
    class terrain(SDog2RRWCfg.terrain):
        num_rows = 10
        num_cols = 10
        selected = "TerrainPerlin"
        TerrainPerlin_kwargs = dict(
            zScale=0.05,
            frequency=10,
        )
        unify = False
        max_init_terrain_level = 1
        curriculum = False
        measure_heights = True


class SDog2RemoteGoalCfgPPO(SDog2RRWCfgPPO):
    class policy(SDog2RRWCfgPPO.policy):
        has_scan = True if "height_measurements" in SDog2RemoteGoalCfg.env.obs_components else False

    class runner(SDog2RRWCfgPPO.runner):
        amp_reward_coeff = 0.5
        resume = False
        load_run = ""
        run_name = "SDog2RemoteGoal_noResume"
        save_interval = 2000
        max_iterations = 12000

    class estimator(SDog2RRWCfgPPO.estimator):
        train_with_estimated_states = True
        train_together = False
        ppo_train_together = False
        estimator_loss_coeff = 0.1
        class_loss_coeff = 0.0
