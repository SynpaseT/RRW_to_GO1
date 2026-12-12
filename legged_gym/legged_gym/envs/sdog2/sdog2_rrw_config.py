"""Base RRW configuration for SDog2 (RS02 actuators, Z-up OBJ meshes, 10.56 kg)."""

import os.path as osp
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class SDog2RRWCfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        num_envs = 2048  # Sized cleanly for 8 GB Laptop GPU VRAM w/ zero PhysX broadphase warnings
        num_observations = 67
        use_lin_vel = True
        privileged_use_lin_vel = True
        goal_command = True
        episode_length_s = 8
        obs_components = [
            "proprio_with_goal",  # 49
            "robot_friction",     # 1
            "stumble_state",      # 17
        ]
        privileged_obs_components = [
            "proprio_with_goal",
            "robot_friction",
            "stumble_state",
        ]
        estimated_obs_components = [  # First entry must be lin_vel
            "lin_vel",
            "robot_friction",
            "stumble_state",
        ]
        transition_states_components = [
            "dof_pos",
            "base_height",
            "base_lin_vel",
            "base_ang_vel",
        ]

    class sensor:
        class forward_camera:
            resolution = [16, 16]
            position = [0.15, 0.0, 0.03]
            rotation = [0.0, 0.0, 0.0]

        class proprioception:
            delay_action_obs = False
            latency_range = [0.04 - 0.0025, 0.04 + 0.0075]
            latency_resample_time = 2.0

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.32]  # [m]
        zero_actions = True
        # A1's default pose (front thigh 0.8 / rear thigh 1.0 / calf 1.5) mapped through the
        # SDog2 axis signs. This matches the AMP data mean pose (thigh ~0.77/0.91, calf ~1.54),
        # so the policy needs little action offset to hold the AMP-style stance.
        # NOTE: the earlier STAND pose (0.9 / 1.8) sat ~0.25 rad away from the AMP stance and,
        # with kp=25 sag, saturated the tanh action on the rear calves -> robot could only stand.
        default_joint_angles = {
            "FL_hip_joint": -0.1,
            "FL_thigh_joint": -0.8,
            "FL_calf_joint": 1.5,

            "FR_hip_joint": 0.1,
            "FR_thigh_joint": 0.8,
            "FR_calf_joint": -1.5,

            "RL_hip_joint": 0.1,
            "RL_thigh_joint": -1.0,
            "RL_calf_joint": 1.5,

            "RR_hip_joint": -0.1,
            "RR_thigh_joint": 1.0,
            "RR_calf_joint": -1.5,
        }

    class goal_command:
        class ranges:
            goal_x = [0.0, 3.5]
            goal_y = [0.0, 3.5]
            goal_yaw = [-3.14, 3.14]
            start_time = [0.0, 0.0]

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = "trimesh"
        num_rows = 10
        num_cols = 10
        selected = "TerrainPerlin"
        max_init_terrain_level = 1
        border_size = 0
        slope_treshold = 20.0
        unify = False
        curriculum = False
        measure_heights = True
        horizontal_scale = 0.025
        TerrainPerlin_kwargs = dict(
            zScale=0.05,
            frequency=10,
        )

    class commands(LeggedRobotCfg.commands):
        heading_command = False
        resampling_time = 15.0

        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [-1.0, 1.0]
            lin_vel_y = [-0.5, 0.5]
            ang_vel_yaw = [-1.0, 1.0]

    class control(LeggedRobotCfg.control):
        control_type = "P"
        stiffness = {"joint": 25.0}   # RS02 PD from sdog2.py / sim/robot.py
        damping = {"joint": 0.5}
        # Per-DOF action scale (FL, FR, RL, RR): hip=0.25, thigh/calf=0.75.
        # Actor output is tanh-bounded; with kp=25 and 10.6 kg the gravity sag alone needs ~0.3 rad,
        # so 0.5 rad of range left almost no authority for stepping. 0.75 restores headroom.
        action_scale = [0.25, 0.75, 0.75] * 4
        decimation = 4                # sim.dt=0.005 -> 50 Hz policy
        torque_limits = 17.0          # RS02 peak effort [Nm]
        use_rs02_torque_envelope = True
        full_torque_speed = 20.944    # [rad/s]
        max_joint_speed = 42.935      # [rad/s]
        computer_clip_torque = False
        motor_clip_torque = False

    class asset(LeggedRobotCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/sdog2/urdf/sdog2.urdf"
        name = "sdog2"
        foot_name = "foot"
        flip_visual_attachments = False  # SDog2 OBJ meshes are already Z-up
        collapse_fixed_joints = True     # *_foot_fixed uses dont_collapse="true"
        self_collisions = 1              # Matches sdog2.xml contype=2, conaffinity=1
        penalize_contacts_on = ["base", "hip", "thigh", "calf", "foot"]
        terminate_after_contacts_on = ["base"]
        front_hip_names = ["FR_hip_joint", "FL_hip_joint"]
        rear_hip_names = ["RR_hip_joint", "RL_hip_joint"]
        collision_body_names = ["base", "hip", "thigh", "calf", "foot"]
        step_num = 20

    class termination:
        termination_terms = [
            "roll",
            "pitch",
            "z_low",
            "z_high",
        ]
        roll_kwargs = dict(threshold=1.0, tilt_threshold=1.5)
        pitch_kwargs = dict(threshold=1.6, jump_threshold=1.6, leap_threshold=1.5)
        z_low_kwargs = dict(threshold=0.14)
        z_high_kwargs = dict(threshold=1.5)
        out_of_track_kwargs = dict(threshold=1.0)
        stuck_kwargs = dict(threshold=0.1, steps=20, recover_steps=50)
        check_obstacle_conditioned_threshold = True
        timeout_at_border = False
        timeout_at_finished = True

    class domain_rand(LeggedRobotCfg.domain_rand):
        randomize_com = True

        class com_range:
            x = [-0.10, 0.10]
            y = [-0.05, 0.05]
            z = [-0.03, 0.03]

        randomize_motor = True
        leg_motor_strength_range = [0.9, 1.1]

        randomize_base_mass = True
        added_mass_range = [-0.5, 2.0]  # SDog2 nominal mass is 10.56 kg

        randomize_friction = True
        friction_range = [0.1, 2.0]

        init_base_pos_range = dict(x=[-0.2, 0.2], y=[-0.2, 0.2])
        init_base_vel_range = [-0.5, 0.5]
        init_base_rot_range = dict(roll=[0, 0], pitch=[0, 0], yaw=[-3.14, 3.14])
        init_dof_pos_ratio_range = [0.7, 1.3]

        push_robots = True
        push_interval_s = 9
        max_push_vel_xy = 0.8
        max_push_vel_ang = 0.5

    class rewards(LeggedRobotCfg.rewards):
        only_positive_rewards = False
        soft_dof_pos_limit = 0.9
        max_contact_force = 50.0
        tracking_sigma = 0.25
        base_height_target = 0.31
        time_goal_reward = 0.8
        velocity_limit = 0.8

        class scales:
            # task reward
            get_goal = 8.0
            stand_still_at_finish = -1.0
            velocity_at_finish = -1.0
            stall = -2.0
            goal_heading = 2.0
            vel_safe = 2.0
            # smooth / hardware safety reward
            legs_energy_substeps = -1e-6
            alive = 3.0
            exceed_dof_pos_limits = -0.01
            exceed_torque_limits_l1norm = -2.0
            orientation = -0.5
            feet_contact_forces = -5e-3
            termination = -20.0
            feet_air_time_l1 = 0.1
            dof_vel = -0.002
            dof_acc = -2e-6
            front_hip_pos = -0.1
            rear_hip_pos = -0.1
            foot_contact = -2e-5
            ang_vel_xy = -0.2

    class normalization(LeggedRobotCfg.normalization):
        class obs_scales(LeggedRobotCfg.normalization.obs_scales):
            forward_depth = 1.0
            base_pose = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
            engaging_block = 1.0
            robot_config = 1.0
            robot_friction = 1.0

        height_measurement_offset = -0.3

    class noise(LeggedRobotCfg.noise):
        add_noise = True

        class noise_scales(LeggedRobotCfg.noise.noise_scales):
            lin_vel = 0.05
            robot_config = 0.0
            height_measurements = 0.0

    class viewer(LeggedRobotCfg.viewer):
        pos = [0, 0, 5]
        lookat = [5.0, 5.0, 2.0]
        draw_volume_sample_points = False

    class curriculum:
        no_moveup_when_fall = False

    class sim(LeggedRobotCfg.sim):
        class physx(LeggedRobotCfg.sim.physx):
            max_gpu_contact_pairs = 2**22


logs_root = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))), "logs")


class SDog2RRWCfgPPO(LeggedRobotCfgPPO):
    class policy(LeggedRobotCfgPPO.policy):
        scan_encoder_dims = None
        stumble_encoder_dims = [32, 16, 4]
        rnn_type = "lstm"
        mu_activation = "tanh"
        activation = "elu"
        has_scan = False

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01
        clip_min_std = 0.05
        num_mini_batches = 8

    class runner(LeggedRobotCfgPPO.runner):
        policy_class_name = "ActorCriticRecurrent"
        algorithm_class_name = "PPO"
        experiment_name = "rrw_sdog2"
        num_steps_per_env = 50
        amp_reward_coeff = 0.5
        resume = False
        load_run = ""
        save_interval = 2000
        max_iterations = 12000

    class estimator:
        train_with_estimated_states = True
        train_together = False
        learning_rate = 1.0e-4
        input_dim = 46
        rnn_type = "lstm"
        rnn_hidden_size = 256
        latent_encoder_hidden_dims = [256, 128]
        estimator_decay = 0.996
        decay_start_step = 0
        ppo_train_together = False
        estimator_loss_coeff = 0.1
        class_loss_coeff = 0.0

    class discriminator:
        state_size = 19
        hidden_sizes = [1024, 512]
        learning_rate = 1.0e-4
        file_path = "./sdog2_mpc_retargeted.npy"
        batch_size = 1024
        gradient_penalty = 10
