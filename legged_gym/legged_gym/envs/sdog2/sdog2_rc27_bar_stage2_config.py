"""Phase 3 (Stage 2): Joint PPO + Estimator annealing to blind proprioceptive RC27 bar crossing."""

from legged_gym.envs.sdog2.sdog2_rc27_bar_stage1_config import (
    SDog2RC27BarStage1Cfg,
    SDog2RC27BarStage1CfgPPO,
)


class SDog2RC27BarStage2Cfg(SDog2RC27BarStage1Cfg):
    pass


class SDog2RC27BarStage2CfgPPO(SDog2RC27BarStage1CfgPPO):
    class runner(SDog2RC27BarStage1CfgPPO.runner):
        amp_reward_coeff = 0.1
        resume = True
        load_run = ""  # Set via --load_run or update after Phase 2 Stage 1 finishes
        run_name = "SDog2RC27BarStage2"
        save_interval = 2000
        max_iterations = 34000

    class estimator(SDog2RC27BarStage1CfgPPO.estimator):
        train_with_estimated_states = True
        train_together = True
        ppo_train_together = True
        estimator_decay = 0.996
        decay_start_step = 0
        estimator_loss_coeff = 0.0
        class_loss_coeff = 0.0
