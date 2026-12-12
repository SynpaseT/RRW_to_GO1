"""Phase 0 verification suite for SDog2 + RC27 bar tasks in Robust Robot Walker.

Verifies without starting long training:
1. Cylinder trimesh outward normals & RC27 L0..L9 top/bottom clearances
2. SDog2 URDF load: mass, DOF order, body indices (feet/calf/17 stumble bodies), limits
3. Zero-action standing stability, RS02 torque envelope, and stumble_state contact response
4. End-to-end 3-iteration training smoke test on Stage 1 (4096 envs) & Stage 2 (512 envs)
5. A1 baseline regression smoke test (`a1_bartrack` with official checkpoint)
"""

import os
import sys
import tempfile
import time
import numpy as np
import isaacgym  # must precede torch
import torch

from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.terrain.rc27_bar import cylinder_trimesh, load_rc27_levels


def check_cylinder_normals():
    p0 = np.array([0.0, -1.0, 0.2])
    p1 = np.array([0.0, 1.0, 0.2])
    r = 0.0375
    v, t = cylinder_trimesh(p0, p1, r, segments=16)
    center = 0.5 * (p0 + p1)
    v0, v1, v2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    tri_centers = (v0 + v1 + v2) / 3.0
    dots = np.sum(normals * (tri_centers - center[None, :]), axis=1)
    assert np.all(dots > 0), f"Inward-facing cylinder triangle detected! min dot={dots.min()}"
    levels = load_rc27_levels("/home/taker/3D/RC27_barrier_MJCF/obstacles")
    assert len(levels) == 10
    assert abs(levels[0]["top_height"] - 0.120) < 1e-6
    assert abs(levels[6]["top_height"] - 0.200) < 1e-6
    assert abs(levels[9]["top_height"] - 0.250) < 1e-6
    print("[PASS] Cylinder normals outward & RC27 L0..L9 specs parsed accurately:")
    for lv in levels:
        gap = lv["center_z"] - lv["radius"]
        print(f"       L{lv['level']}: top={lv['top_height']*1000:5.1f} mm, center={lv['center_z']*1000:5.1f} mm, under_gap={gap*1000:5.1f} mm, r={lv['radius']*1000:.1f} mm")


def run_check(mode):
    if mode == "geometry":
        check_cylinder_normals()
        return

    args = get_args()
    args.headless = True

    if mode == "sdog2_physics":
        env_cfg, _ = task_registry.get_cfgs("sdog2_remotegoal")
        env_cfg.env.num_envs = 16
        env_cfg.domain_rand.randomize_base_mass = False
        env_cfg.domain_rand.randomize_com = False
        env_cfg.domain_rand.push_robots = False
        env_cfg.domain_rand.init_dof_pos_ratio_range = [1.0, 1.0]
        env_cfg.domain_rand.init_base_vel_range = [0.0, 0.0]
        env_cfg.domain_rand.init_base_rot_range = dict(roll=[0, 0], pitch=[0, 0], yaw=[0, 0])
        env_cfg.terrain.TerrainPerlin_kwargs = dict(zScale=0.0, frequency=10)

        env, _ = task_registry.make_env("sdog2_remotegoal", args=args, env_cfg=env_cfg)
        body_props = env.gym.get_actor_rigid_body_properties(env.envs[0], env.actor_handles[0])
        total_mass = sum(p.mass for p in body_props)
        assert abs(total_mass - 10.5566) < 0.02, f"Unexpected mass: {total_mass}"
        print(f"[PASS] SDog2 asset loaded: mass={total_mass:.4f} kg, bodies={env.num_bodies}, dofs={env.num_dofs}")
        print(f"       dof_names={list(env.dof_names)}")
        print(f"       feet_indices={env.feet_indices.tolist()}, calf_indices={env.calf_indices.tolist()}, stumble_bodies={len(env.collision_body_indices)}")
        print(f"       num_obs={env.num_obs}, num_privileged_obs={env.num_privileged_obs}, num_estimated={env.num_estimated}")

        env.reset()
        zero_act = torch.zeros((env.num_envs, env.num_actions), device=env.device)
        max_torque_seen = 0.0
        for step in range(100):
            obs, priv, rew, dones, infos = env.step(zero_act)
            assert torch.isfinite(obs).all(), f"NaN/Inf in obs at step {step}"
            assert torch.isfinite(rew).all(), f"NaN/Inf in rew at step {step}"
            max_torque_seen = max(max_torque_seen, float(env.torques.abs().max().item()))
        z_mean = float((env.root_states[:, 2] - env.env_origins[:, 2]).mean().item())
        foot_fz = env.contact_forces[:, env.feet_indices, 2].mean(dim=0).cpu().numpy()
        grav_z = float(env.projected_gravity[:, 2].mean().item())
        stumble_slice = obs[:, -17:].mean(dim=0).cpu().numpy()
        assert max_torque_seen <= 17.001, f"RS02 torque envelope violated: {max_torque_seen}"
        assert 0.20 < z_mean < 0.31, f"Unexpected standing height: {z_mean}"
        assert grav_z < -0.98, f"Robot tilted during zero-action stand: projected_gravity_z={grav_z}"
        assert np.all(foot_fz > 10.0), f"Feet not supporting weight: {foot_fz}"
        print(f"[PASS] Zero-action 2.0s stand: base_z={z_mean:.4f} m (expected ~0.224m w/ kp=25 static sag), grav_z={grav_z:.4f}, max_torque={max_torque_seen:.2f} Nm, foot_fz={np.round(foot_fz, 1)} N")
        print(f"       stumble_state(17) mean={np.round(stumble_slice, 2)}")

    elif mode == "sdog2_stage1_smoke":
        env_cfg, train_cfg = task_registry.get_cfgs("sdog2_rc27bar_stage1")
        env_cfg.env.num_envs = int(os.environ.get("SMOKE_ENVS", "2048"))
        train_cfg.runner.resume = False
        train_cfg.runner.max_iterations = 3
        with tempfile.TemporaryDirectory(prefix="rrw_sdog2_smoke_") as tmpdir:
            t0 = time.time()
            env, env_cfg = task_registry.make_env("sdog2_rc27bar_stage1", args=args, env_cfg=env_cfg)
            runner, train_cfg = task_registry.make_alg_runner(
                env=env, name="sdog2_rc27bar_stage1", args=args, env_cfg=env_cfg, train_cfg=train_cfg, log_root=tmpdir, save_cfg=False
            )
            t_init = time.time() - t0
            t1 = time.time()
            runner.learn(num_learning_iterations=3, init_at_random_ep_len=True)
            t_learn = time.time() - t1
            mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            fps = (3 * train_cfg.runner.num_steps_per_env * env_cfg.env.num_envs) / max(t_learn, 1e-6)
            print(f"[PASS] sdog2_rc27bar_stage1 smoke ({env_cfg.env.num_envs} envs x 3 iters): init={t_init:.1f}s, learn={t_learn:.1f}s, fps={fps:.0f}, peak_vram={mem_gb:.2f} GB")

    elif mode == "sdog2_stage2_smoke":
        env_cfg, train_cfg = task_registry.get_cfgs("sdog2_rc27bar_stage2")
        env_cfg.env.num_envs = int(os.environ.get("SMOKE_ENVS", "512"))
        train_cfg.runner.resume = False
        train_cfg.runner.max_iterations = 3
        with tempfile.TemporaryDirectory(prefix="rrw_sdog2_smoke_") as tmpdir:
            env, env_cfg = task_registry.make_env("sdog2_rc27bar_stage2", args=args, env_cfg=env_cfg)
            runner, train_cfg = task_registry.make_alg_runner(
                env=env, name="sdog2_rc27bar_stage2", args=args, env_cfg=env_cfg, train_cfg=train_cfg, log_root=tmpdir, save_cfg=False
            )
            runner.learn(num_learning_iterations=3, init_at_random_ep_len=True)
            obs = env.get_observations()
            with torch.no_grad():
                act_play = runner.alg.act_play(obs.detach())
            assert torch.isfinite(act_play).all() and act_play.shape == (env_cfg.env.num_envs, 12)
            print(f"[PASS] sdog2_rc27bar_stage2 smoke ({env_cfg.env.num_envs} envs x 3 iters) & blind act_play verified")

    elif mode == "sdog2_track_smoke":
        env_cfg, train_cfg = task_registry.get_cfgs("sdog2_rc27bar_track")
        env_cfg.env.num_envs = 32
        train_cfg.runner.resume = False
        env, env_cfg = task_registry.make_env("sdog2_rc27bar_track", args=args, env_cfg=env_cfg)
        runner, train_cfg = task_registry.make_alg_runner(
            env=env, name="sdog2_rc27bar_track", args=args, env_cfg=env_cfg, train_cfg=train_cfg, log_root=None, save_cfg=False
        )
        env.reset()
        obs = env.get_observations()
        for _ in range(20):
            with torch.no_grad():
                act = runner.alg.act_play(obs.detach())
            obs, _, _, _, _ = env.step(act)
            assert torch.isfinite(obs).all()
        print(f"[PASS] sdog2_rc27bar_track smoke: {len(env.terrain.bar_meta)} RC27 bars placed along 60 m track")
        print(f"       first bar={env.terrain.bar_meta[0]}, L6 bar={env.terrain.bar_meta[6]}, last bar={env.terrain.bar_meta[-1]}")

    elif mode == "a1_regression":
        args.load_run = "checkpoint"
        env_cfg, train_cfg = task_registry.get_cfgs("a1_bartrack")
        env_cfg.env.num_envs = 16
        env_cfg.terrain.curriculum = False  # matches track.py line 45 (num_rows=1)
        env_cfg.terrain.unify = False       # matches track.py line 49
        train_cfg.runner.resume = True
        env, env_cfg = task_registry.make_env("a1_bartrack", args=args, env_cfg=env_cfg)
        runner, train_cfg = task_registry.make_alg_runner(
            env=env, name="a1_bartrack", args=args, env_cfg=env_cfg, train_cfg=train_cfg, save_cfg=False
        )
        env.reset()
        obs = env.get_observations()
        for _ in range(30):
            with torch.no_grad():
                act = runner.alg.act_play(obs.detach())
            obs, _, _, _, _ = env.step(act)
            assert torch.isfinite(obs).all()
        print(f"[PASS] a1_bartrack baseline regression verified with official checkpoint (iter={runner.current_learning_iteration})")


if __name__ == "__main__":
    mode = os.environ.get("PHASE0_MODE", "geometry")
    run_check(mode)
