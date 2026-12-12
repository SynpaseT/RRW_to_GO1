import json
from pathlib import Path

import isaacgym
import torch

import legged_gym.envs
from legged_gym.utils import get_args, task_registry


def resume(args):
    if args.task != "sdog2_vel_rc27_stage2" or not args.weights:
        raise ValueError("Select the SDog2 RC27 Stage 2 task and supply --weights")
    path = Path(args.weights).resolve(strict=True)
    saved = json.loads((path.parent / "config.json").read_text())
    stage_start = saved["runner"]["checkpoint"]
    stage_end = stage_start + saved["runner"]["max_iterations"]
    checkpoint = torch.load(path, map_location="cpu")
    next_iter = checkpoint["iter"] + 1
    if not stage_start < checkpoint["iter"] < stage_end or path.name != f"model_{checkpoint['iter']}.pt":
        raise ValueError("Select an intermediate Stage 2 checkpoint")
    if args.num_envs not in (saved["env"]["num_envs"], 512):
        raise ValueError("Use the original environment count or the 512-environment fallback")

    cfg, training = task_registry.get_cfgs(args.task)
    cfg.seed = saved["seed"]
    args.seed = saved["seed"]
    args.resume = False
    training.runner.resume = False
    training.runner.save_interval = saved["runner"]["save_interval"]
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=cfg)
    runner, _ = task_registry.make_alg_runner(env, args.task, args, training, save_cfg=False)
    runner.cfg["reset_std_on_load"] = None
    runner.load(str(path))
    runner.alg.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
    if "estimator_optimizer_state_dict" in checkpoint:
        runner.alg.estimator_optimizer.load_state_dict(checkpoint["estimator_optimizer_state_dict"])
    else:
        print("The existing checkpoint has estimator weights but predates estimator optimizer saves.")
    runner.log_dir = str(path.parent)
    runner.current_learning_iteration = next_iter
    print(f"Resuming Stage 2 at {next_iter}/{stage_end} from {path}")
    runner.learn(
        num_learning_iterations=stage_end - next_iter,
        init_at_random_ep_len=True,
        estimator_iteration_offset=next_iter - stage_start,
    )


if __name__ == "__main__":
    resume(get_args([dict(name="--weights", type=str)]))
