# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Literal

from isaaclab.utils import configclass

# 这个文件集中定义第二阶段 flow matching 蒸馏需要的配置类。
# 内容分成三块：
# 1. TeacherBank 的 manifest / teacher 路由配置；
# 2. Transformer flow student 的网络结构配置；
# 3. FlowDistillation 算法本身的训练超参数配置。


@configclass
class RslRlTeacherBankCfg:
    """按 motion clip 路由到 specialist teacher 的配置。"""

    manifest_path: str = ""
    """定义 ``motion_file -> teacher_pt`` 映射的 JSON manifest 路径。"""

    motion_file_key: str = "motion_file"
    """manifest 中 motion 文件路径对应的字段名。"""

    teacher_path_key: str = "teacher_pt"
    """manifest 中 teacher 导出策略路径对应的字段名。"""

    allow_missing_teachers: bool = False
    """是否允许 manifest 里先存在还没训练好的 teacher 项。"""


@configclass
class RslRlFlowMatchingTransformerPolicyCfg:
    """OmniXtreme 风格 Transformer flow student 的配置。"""

    class_name: str = "FlowMatchingTransformerPolicy"

    token_mlp_hidden_dims: list[int] = [256, 256]
    """每类 token 进入 Transformer 之前的两层预处理 MLP 宽度。"""

    token_dim: int = 256
    """观测 token 的隐藏维度。"""

    transformer_num_layers: int = 4
    """Transformer encoder 层数。

    这里保留为显式配置，方便后续和论文最终设定完全对齐。
    """

    transformer_num_heads: int = 8
    """Transformer encoder 的注意力头数。"""

    transformer_ff_dim: int = 1024
    """每个 Transformer block 内前馈层的宽度。"""

    transformer_dropout: float = 0.0
    """Transformer 内部 dropout。"""

    history_length: int = 15
    """期望的 proprio history 长度。"""

    state_embedding_dim: int = 1024
    """Transformer 编码后 pooled state embedding 的维度。"""

    time_embedding_dim: int = 1024
    """正弦时间步 embedding 的维度。"""

    flow_head_hidden_dims: list[int] = [2048, 2048, 2048]
    """flow head MLP 的隐藏层宽度。"""

    action_sampling_steps: int = 5
    """从 flow 中采样动作时使用的 Euler 步数。"""

    init_noise_std: float = 0.1
    """仅用于 runner 统计输出的动作噪声标准差。"""


@configclass
class RslRlFlowDistillationAlgorithmCfg:
    """FlowDistillation 算法的训练配置。"""

    class_name: str = "FlowDistillation"

    # 这几项沿用现有 distillation 训练框架的节奏控制。
    num_learning_epochs: int = 1
    gradient_length: int = 15
    mini_batch_size: int = 1024
    """每个 rollout step 中用于 flow student 更新的 env mini-batch 大小。"""

    learning_rate: float = 1.0e-4
    max_grad_norm: float = 1.0

    flow_beta_alpha: float = 1.0
    """采样 flow 时间步时 Beta 分布的 alpha 参数。"""

    flow_beta_beta: float = 1.0
    """采样 flow 时间步时 Beta 分布的 beta 参数。"""

    dagger_beta_start: float = 1.0
    """训练开始时 teacher action 用于 rollout 的概率。"""

    dagger_beta_end: float = 0.0
    """衰减结束后 teacher action 用于 rollout 的概率。"""

    dagger_beta_decay_steps: int = 2000
    """DAgger teacher 概率衰减所覆盖的更新步数。"""

    loss_type: Literal["mse", "huber"] = "mse"
    """flow matching 回归损失类型。"""

    teacher_bank_cfg: RslRlTeacherBankCfg = RslRlTeacherBankCfg()
    """TeacherBank 的路由配置。"""
