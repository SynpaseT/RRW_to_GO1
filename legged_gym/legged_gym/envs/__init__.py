# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from .base.robot_field_noisy import RobotFieldNoisy
from legged_gym.utils.task_registry import task_registry

from .a1.a1_remote_goal_config import A1RemoteGoalCfg, A1RemoteGoalCfgPPO
task_registry.register( "a1_remotegoal", RobotFieldNoisy, A1RemoteGoalCfg(), A1RemoteGoalCfgPPO() )
from .a1.a1_mix_goal_stage1_config import A1MixStage1GoalCfg, A1MixStage1GoalCfgPPO
task_registry.register( "a1_mixgoalstage1", RobotFieldNoisy, A1MixStage1GoalCfg(), A1MixStage1GoalCfgPPO() )
from .a1.a1_mix_goal_stage2_config import A1MixStage2GoalCfg, A1MixStage2GoalCfgPPO
task_registry.register( "a1_mixgoalstage2", RobotFieldNoisy, A1MixStage2GoalCfg(), A1MixStage2GoalCfgPPO() )

from .a1.a1_bar_track_config import A1BarTrackCfg, A1BarTrackCfgPPO
task_registry.register( "a1_bartrack", RobotFieldNoisy, A1BarTrackCfg(), A1BarTrackCfgPPO() )

from .sdog2.sdog2_env import SDog2FieldNoisy
from .sdog2.sdog2_remote_goal_config import SDog2RemoteGoalCfg, SDog2RemoteGoalCfgPPO
task_registry.register( "sdog2_remotegoal", SDog2FieldNoisy, SDog2RemoteGoalCfg(), SDog2RemoteGoalCfgPPO() )
from .sdog2.sdog2_rc27_bar_stage1_config import SDog2RC27BarStage1Cfg, SDog2RC27BarStage1CfgPPO
task_registry.register( "sdog2_rc27bar_stage1", SDog2FieldNoisy, SDog2RC27BarStage1Cfg(), SDog2RC27BarStage1CfgPPO() )
from .sdog2.sdog2_rc27_bar_stage2_config import SDog2RC27BarStage2Cfg, SDog2RC27BarStage2CfgPPO
task_registry.register( "sdog2_rc27bar_stage2", SDog2FieldNoisy, SDog2RC27BarStage2Cfg(), SDog2RC27BarStage2CfgPPO() )
from .sdog2.sdog2_rc27_bar_track_config import SDog2RC27BarTrackCfg, SDog2RC27BarTrackCfgPPO
task_registry.register( "sdog2_rc27bar_track", SDog2FieldNoisy, SDog2RC27BarTrackCfg(), SDog2RC27BarTrackCfgPPO() )

from .sdog2.sdog2_rc27_mix_stage1_config import SDog2RC27MixStage1Cfg, SDog2RC27MixStage1CfgPPO
task_registry.register("sdog2_rc27mix_stage1", SDog2FieldNoisy,
                       SDog2RC27MixStage1Cfg(), SDog2RC27MixStage1CfgPPO())

from .sdog2.sdog2_idle_config import SDog2IdleCfg, SDog2IdleCfgPPO, SDog2IdleEnv
task_registry.register("sdog2_remotegoal_idle", SDog2IdleEnv, SDog2IdleCfg(), SDog2IdleCfgPPO())

from .sdog2.sdog2_vel_env import SDog2VelEnv, SDog2VelRoughV3Env
from .sdog2.sdog2_vel_config import (
    SDog2VelRoughCfg,
    SDog2VelRoughCfgPPO,
    SDog2VelRoughV3Cfg,
    SDog2VelRoughV3CfgPPO,
    SDog2VelRC27Stage1Cfg,
    SDog2VelRC27Stage1CfgPPO,
    SDog2VelRC27Stage2Cfg,
    SDog2VelRC27Stage2CfgPPO,
    SDog2VelRC27HighBarCfg,
    SDog2VelRC27HighBarCfgPPO,
)
task_registry.register("sdog2_vel_rough", SDog2VelEnv, SDog2VelRoughCfg(), SDog2VelRoughCfgPPO())
task_registry.register("sdog2_vel_rough_v3", SDog2VelRoughV3Env, SDog2VelRoughV3Cfg(), SDog2VelRoughV3CfgPPO())
from .sdog2.sdog2_vel_rough_ab import (
    SDog2VelRC27GatedCfg, SDog2VelRC27GatedCfgPPO,
    SDog2VelRoughABCfg, SDog2VelRoughABCfgPPO, SDog2VelRoughABEnv,
)
task_registry.register("sdog2_vel_rough_ab", SDog2VelRoughABEnv, SDog2VelRoughABCfg(), SDog2VelRoughABCfgPPO())
task_registry.register("sdog2_vel_rc27_gated", SDog2VelRoughABEnv, SDog2VelRC27GatedCfg(), SDog2VelRC27GatedCfgPPO())
task_registry.register("sdog2_vel_rc27_stage1", SDog2VelEnv, SDog2VelRC27Stage1Cfg(), SDog2VelRC27Stage1CfgPPO())
task_registry.register("sdog2_vel_rc27_stage2", SDog2VelEnv, SDog2VelRC27Stage2Cfg(), SDog2VelRC27Stage2CfgPPO())
task_registry.register("sdog2_vel_rc27_highbar", SDog2VelEnv, SDog2VelRC27HighBarCfg(), SDog2VelRC27HighBarCfgPPO())
