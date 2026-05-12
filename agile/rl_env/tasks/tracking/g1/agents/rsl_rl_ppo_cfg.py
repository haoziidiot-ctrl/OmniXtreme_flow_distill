# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from isaaclab.utils import configclass

from agile.rl_env.rsl_rl import (  # noqa: F401
    RslRlFlowDistillationAlgorithmCfg,
    RslRlFlowMatchingTransformerPolicyCfg,
    RslRlL2C2Cfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRewardNormalizationCfg,
    RslRlTeacherBankCfg,
)

# 这个文件同时放第一阶段 PPO 配置和第二阶段 flow distillation 配置。
# 这次新增的 `G1FlatFlowDistillRunnerCfg` 对应新的 stage-2 训练入口。


@configclass
class G1FlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 250
    experiment_name = "g1_flat"
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        reward_normalization_cfg=RslRlRewardNormalizationCfg(
            decay=0.999,  # ~693 steps half-life
            epsilon=1e-2,
        ),
        l2c2_cfg=RslRlL2C2Cfg(
            lambda_actor=1.0,
            lambda_critic=0.1,
        ),
    )


@configclass
class G1FlatFlowDistillRunnerCfg(RslRlOnPolicyRunnerCfg):
    """tracking/g1 第二阶段 flow distillation 的 runner 配置。"""

    seed = 42
    num_steps_per_env = 24
    max_iterations = 30_000
    save_interval = 300
    experiment_name = "g1_flat_flow_distill"
    run_name = "g1_flat_flow_distill"
    empirical_normalization = False

    # student policy 的结构配置。
    policy = RslRlFlowMatchingTransformerPolicyCfg(
        token_mlp_hidden_dims=[256, 256],
        token_dim=256,
        transformer_num_layers=4,
        transformer_num_heads=8,
        transformer_ff_dim=1024,
        transformer_dropout=0.0,
        history_length=15,
        state_embedding_dim=1024,
        time_embedding_dim=1024,
        flow_head_hidden_dims=[2048, 2048, 2048],
        action_sampling_steps=5,
        init_noise_std=0.1,
    )

    # flow matching / DAgger / TeacherBank 的训练配置。
    algorithm = RslRlFlowDistillationAlgorithmCfg(
        num_learning_epochs=1,
        gradient_length=15,
        mini_batch_size=1024,
        learning_rate=1.0e-4,
        max_grad_norm=1.0,
        flow_beta_alpha=1.0,
        flow_beta_beta=1.0,
        dagger_beta_start=1.0,
        dagger_beta_end=0.0,
        dagger_beta_decay_steps=2000,
        teacher_bank_cfg=RslRlTeacherBankCfg(
            manifest_path="",
            allow_missing_teachers=True,
        ),
    )
