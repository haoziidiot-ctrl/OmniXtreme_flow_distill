# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from agile.common.teacher_manifest import resolve_motion_files_from_manifest
from agile.rl_env import mdp

from .flat_env_cfg import G1FlatEnvCfg

# 这个文件定义 tracking/g1 的第二阶段环境配置。
# 它不是重写一套全新的任务，而是在原有 `G1FlatEnvCfg` 基础上：
# 1. 改 observation 组织方式，让 student 能拿到结构化的 15 步历史；
# 2. 给 teacher 观测增加 `motion_id`，让 TeacherBank 能做路由；
# 3. 支持通过 manifest 固定 `motion_files` 顺序。


@configclass
class G1FlowDistillObservationsCfg:
    """第二阶段 flow distillation 使用的 observation group。"""

    @configclass
    class PolicyCfg(ObsGroup):
        # 这组观测给 student policy 使用。
        # 这里保持 tracking 的基础语义不变，但不再直接拼平，
        # 这样后面可以在 policy 内部按 token 语义拆分。
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion_anchor_ori_b = ObsTerm(
            func=mdp.motion_anchor_ori_b,
            params={"command_name": "motion"},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = False
            # 第二阶段 student 需要 15 步 proprio history。
            self.history_length = 15
            self.flatten_history_dim = False

    @configclass
    class TeacherCfg(ObsGroup):
        # teacher 观测和 student 基本一致，但额外加上 motion_id，
        # 这样算法层就知道当前 batch 中每个 env 应该走哪个 specialist teacher。
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion_anchor_ori_b = ObsTerm(
            func=mdp.motion_anchor_ori_b,
            params={"command_name": "motion"},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action)
        motion_id = ObsTerm(func=mdp.motion_id_obs, params={"command_name": "motion"})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    teacher: TeacherCfg = TeacherCfg()


@configclass
class G1FlatFlowDistillEnvCfg(G1FlatEnvCfg):
    """tracking/g1 的第二阶段 specialist-to-unified 蒸馏环境配置。"""

    # 用第二阶段专用的 observation 定义覆盖原来的 flat PPO 观测。
    observations: G1FlowDistillObservationsCfg = G1FlowDistillObservationsCfg()

    # 当提供 manifest 时，会自动把其中的 motion_file 顺序展开到 motion_files。
    motion_manifest_path: str = ""

    def __post_init__(self):
        super().__post_init__()

        if self.motion_manifest_path:
            # 第二阶段不再依赖扫目录，而是用 manifest 固定 motion 顺序，
            # 从而保证 `motion_id -> teacher` 的映射稳定。
            self.commands.motion.motion_files = resolve_motion_files_from_manifest(self.motion_manifest_path)
            self.commands.motion.motion_dir = ""
            self.commands.motion.motion_file = ""
