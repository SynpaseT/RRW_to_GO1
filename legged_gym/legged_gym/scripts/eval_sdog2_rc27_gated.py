import isaacgym
import torch

import legged_gym.envs
from legged_gym.utils import get_args, task_registry


@torch.no_grad()
def evaluate(args):
    cfg, training = task_registry.get_cfgs(args.task)
    cfg.seed = args.seed
    cfg.terrain.curriculum = False
    cfg.terrain.num_cols = 2
    cfg.terrain.col_bar = 1
    cfg.domain_rand.push_robots = False
    cfg.commands.bar_pre_align_prob = 0.0
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=cfg)
    env.terrain_types.zero_()
    env.terrain_levels.fill_(args.row)
    env.env_origins.copy_(env.terrain_origins[env.terrain_levels, env.terrain_types])
    env.reset()
    training.runner.resume = True
    runner, _ = task_registry.make_alg_runner(env, args.task, args, training, save_cfg=False)
    algo = runner.alg
    algo.actor_critic.eval()
    algo.estimator.eval()
    finished = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    success = torch.zeros_like(finished)
    falls = torch.zeros_like(finished)
    stable = torch.zeros_like(env.episode_length_buf)
    for step in range(round(8.0 / env.dt)):
        obs = env.get_observations()
        _, _, _, dones, _ = env.step(algo.act_play(obs))
        eligible = ~finished
        falls |= eligible & dones & ~env.time_out_buf
        stable = torch.where(eligible & ~dones & env.bar_all_crossed, stable + 1, 0)
        cleared = eligible & (stable >= round(0.5 / env.dt))
        success |= cleared
        finished |= dones | cleared
        algo.actor_critic.reset(dones)
        algo.estimator.reset(dones)
        if finished.all():
            break
    print(f"RC27 row={args.row} seed={args.seed} successes={int(success.sum())}/{env.num_envs} falls={int(falls.sum())}")


if __name__ == "__main__":
    args = get_args([dict(name="--row", type=int, default=1)])
    rc27_tasks = ("sdog2_vel_rc27_gated", "sdog2_vel_rc27_stage1", "sdog2_vel_rc27_stage2")
    if args.task not in rc27_tasks or not 0 <= args.row < 10:
        raise ValueError("Select an RC27 velocity task and a terrain row from 0 to 9")
    evaluate(args)
