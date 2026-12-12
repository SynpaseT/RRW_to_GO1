import json
import subprocess
from pathlib import Path

import isaacgym
import torch

import legged_gym.envs
from legged_gym.utils import get_args, task_registry


def train(args):
    tasks = ("sdog2_vel_rough_ab", "sdog2_vel_rc27_gated")
    if args.task not in tasks or args.variant not in ("baseline", "signed", "signed_no_yaw_amp"):
        raise ValueError("Use the gated rough or RC27 task and supply a valid variant")
    if bool(args.warm_start) == bool(args.from_scratch):
        raise ValueError("Specify exactly one of --warm_start or --from_scratch")
    if args.continue_weights and (args.task != "sdog2_vel_rough_ab" or not args.warm_start or args.resume_from):
        raise ValueError("--continue_weights requires a rough --warm_start checkpoint and a new run")
    cfg, training = task_registry.get_cfgs(args.task)
    if args.seed is None:
        args.seed = 1
    cfg.seed = args.seed
    cfg.rewards.signed_motion_gates = args.variant != "baseline"
    cfg.rewards.disable_yaw_amp = args.variant == "signed_no_yaw_amp"
    if args.contact_guard:
        cfg.rewards.scales.yaw_unloaded = -4.0
    if args.gait_refine:
        # Suppress high-frequency shuffling ("小碎步") & single-leg hanging across all motions
        cfg.rewards.amp_max_rough_level = 4
        cfg.rewards.feet_air_time_target = 0.22
        cfg.rewards.feet_air_time_min = -0.15
        cfg.rewards.feet_air_time_max = 0.25
        cfg.rewards.scales.feet_air_time_vel = 2.0
        cfg.rewards.min_phase_duration_s = 0.18
        cfg.rewards.scales.short_phase = -3.0
        cfg.rewards.foot_clearance_target = 0.055
        cfg.rewards.scales.foot_clearance = -2.0
        cfg.rewards.scales.action_rate = -0.015
        cfg.rewards.scales.action_smoothness = -0.012
        cfg.rewards.scales.dof_vel = -3e-4
        cfg.rewards.yaw_unloaded_start_s = 0.38
        cfg.rewards.yaw_unloaded_all_turns = True
        cfg.rewards.unloaded_all_moves = True
        cfg.rewards.scales.yaw_unloaded = -4.0
    if args.amp_reward_coeff is not None:
        if args.amp_reward_coeff < 0:
            raise ValueError("amp_reward_coeff must be non-negative")
        training.runner.amp_reward_coeff = args.amp_reward_coeff
    if args.gp_weight is not None:
        if args.gp_weight < 0:
            raise ValueError("gp_weight must be non-negative")
        training.discriminator.gradient_penalty = args.gp_weight
    if args.turn_reference:
        if args.task != "sdog2_vel_rough_ab" or not cfg.rewards.disable_yaw_amp:
            raise ValueError("The turn reference requires the rough task without generic pure-yaw AMP")
        cfg.rewards.scales.turn_reference = 1.5
    if args.curve_to_yaw or args.yaw_focus:
        if args.task != "sdog2_vel_rough_ab":
            raise ValueError("Yaw curricula are only available on rough terrain")
        cfg.commands.curve_to_yaw = args.curve_to_yaw
        cfg.commands.yaw_focus = args.yaw_focus
        cfg.domain_rand.init_base_pos_range = {"x": [0.0, 0.0], "y": [0.0, 0.0]}
    if args.promote:
        cfg.terrain.freeze_levels = False
    if args.exploration_std is not None:
        if args.exploration_std <= 0:
            raise ValueError("Exploration std must be positive")
        training.policy.init_noise_std = args.exploration_std
    training.runner.warm_start = "" if args.from_scratch else str(Path(args.warm_start).resolve())
    resume = Path(args.resume_from).resolve() if args.resume_from else None
    env, cfg = task_registry.make_env(name=args.task, args=args, env_cfg=cfg)
    runner, training = task_registry.make_alg_runner(
        env, name=args.task, args=args, train_cfg=training, env_cfg=cfg, save_cfg=resume is None,
    )
    if args.checkpoint_hook:
        hook = Path(args.checkpoint_hook).resolve(strict=True)
        save_checkpoint = runner.save

        def save_and_evaluate(path, infos=None):
            save_checkpoint(path, infos)
            try:
                result = subprocess.run(["bash", str(hook), str(Path(path).resolve())], timeout=1200)
                if result.returncode:
                    print(f"Evaluation hook failed for {path}: exit {result.returncode}", flush=True)
            except subprocess.TimeoutExpired:
                print(f"Evaluation hook timed out for {path}", flush=True)

        runner.save = save_and_evaluate
    if resume is not None:
        saved_config = json.loads((resume.parent / "config.json").read_text())
        expected = (
            (saved_config["env"]["num_envs"], env.num_envs),
            (saved_config["seed"], args.seed),
            (saved_config["runner"]["experiment_name"], training.runner.experiment_name),
            (saved_config["runner"]["max_iterations"], training.runner.max_iterations),
            (saved_config["runner"]["save_interval"], training.runner.save_interval),
            (saved_config["rewards"]["signed_motion_gates"], cfg.rewards.signed_motion_gates),
            (saved_config["rewards"]["disable_yaw_amp"], cfg.rewards.disable_yaw_amp),
            (saved_config["commands"].get("curve_to_yaw", False), args.curve_to_yaw),
            (saved_config["commands"].get("yaw_focus", False), args.yaw_focus),
            (saved_config["rewards"]["scales"].get("turn_reference", 0.0) > 0, args.turn_reference),
            (saved_config["rewards"]["scales"].get("yaw_unloaded", 0.0) < 0, (args.contact_guard or args.gait_refine)),
        )
        if any(actual != wanted for actual, wanted in expected):
            raise ValueError("Refusing to resume a checkpoint with a different training configuration")
        checkpoint = torch.load(resume, map_location=runner.device)
        completed = int(checkpoint["iter"]) + 1
        if not 0 < completed < training.runner.max_iterations:
            raise ValueError(f"Invalid intermediate checkpoint iteration: {completed}")
        runner.load(str(resume))
        runner.alg.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
        runner.log_dir = str(resume.parent)
        runner.current_learning_iteration = completed
        print(f"Resuming {resume} at {completed}/{training.runner.max_iterations}", flush=True)
        runner.learn(num_learning_iterations=training.runner.max_iterations - completed, init_at_random_ep_len=True)
        return
    if args.from_scratch:
        print(
            f"Training from scratch with fresh actor/critic/estimator/discriminator; "
            f"variant={args.variant}, amp_coeff={training.runner.amp_reward_coeff}, "
            f"gp_weight={training.discriminator.gradient_penalty}",
            flush=True,
        )
        runner.learn(num_learning_iterations=training.runner.max_iterations, init_at_random_ep_len=True)
        return
    checkpoint = torch.load(training.runner.warm_start, map_location=runner.device)
    if args.continue_weights:
        runner.alg.actor_critic.load_state_dict(checkpoint["model_state_dict"])
        runner.alg.estimator.load_state_dict(checkpoint["estimator_state_dict"])
        runner.alg.discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
        runner.alg.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        runner.alg.discriminator_optimizer.load_state_dict(checkpoint["discriminator_optimizer_state_dict"])
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
        print(f"Continuing rough from {training.runner.warm_start} (source iteration {checkpoint['iter']})", flush=True)
        runner.learn(num_learning_iterations=training.runner.max_iterations, init_at_random_ep_len=True)
        return
    actor = runner.alg.actor_critic
    prefixes = ("actor.", "memory_a.", "stumble_encoder.")
    expected = {key for key in actor.state_dict() if key.startswith(prefixes)}
    source = checkpoint["model_state_dict"]
    if not expected or not expected.issubset(source):
        raise ValueError("Warm start does not contain the recurrent actor weights")
    actor.load_state_dict({key: source[key] for key in expected}, strict=False)
    print(f"Loaded {len(expected)} actor tensors, fresh exploration and optimizers; variant={args.variant}", flush=True)
    runner.learn(num_learning_iterations=training.runner.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    args = get_args([
        dict(name="--variant", type=str),
        dict(name="--warm_start", type=str),
        dict(name="--continue_weights", action="store_true"),
        dict(name="--from_scratch", action="store_true"),
        dict(name="--promote", action="store_true"),
        dict(name="--exploration_std", type=float),
        dict(name="--curve_to_yaw", action="store_true"),
        dict(name="--yaw_focus", action="store_true"),
        dict(name="--turn_reference", action="store_true"),
        dict(name="--contact_guard", action="store_true"),
        dict(name="--gait_refine", action="store_true"),
        dict(name="--amp_reward_coeff", type=float),
        dict(name="--gp_weight", type=float),
        dict(name="--resume_from", type=str),
        dict(name="--checkpoint_hook", type=str),
    ])
    train(args)
