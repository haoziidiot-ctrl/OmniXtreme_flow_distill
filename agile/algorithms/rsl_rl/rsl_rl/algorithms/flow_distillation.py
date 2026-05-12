# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from tensordict import TensorDictBase

from rsl_rl.modules import FlowMatchingTransformerPolicy, TeacherBank
from rsl_rl.storage import RolloutStorage

# 这个文件实现第二阶段的 FlowDistillation 算法。
# 它复用了现有 distillation 的 rollout/storage 结构，但把监督目标改成：
# 1. 先通过 TeacherBank 取到 expert action；
# 2. 用 flow matching 构造 `(x_t, target_velocity)`；
# 3. 用 DAgger 风格的 teacher/student 混合动作推进环境。


def _flatten_tensordict_keys(td: TensorDictBase, keys: list[str]) -> torch.Tensor:
    """按给定键顺序把 TensorDict 展平成一个连续张量。"""
    return torch.cat([td[key].flatten(td.batch_dims) for key in keys], dim=-1)


class FlowDistillation:
    """带 teacher 路由的 flow-matching 蒸馏算法。"""

    policy: FlowMatchingTransformerPolicy

    def __init__(
        self,
        policy,
        num_learning_epochs=1,
        gradient_length=15,
        mini_batch_size=1024,
        learning_rate=1e-4,
        max_grad_norm=1.0,
        loss_type="mse",
        flow_beta_alpha=1.0,
        flow_beta_beta=1.0,
        dagger_beta_start=1.0,
        dagger_beta_end=0.0,
        dagger_beta_decay_steps=2000,
        teacher_bank_cfg: dict | None = None,
        device="cpu",
        multi_gpu_cfg: dict | None = None,
    ):
        # 设备和多卡设置沿用现有 distillation 基础设施。
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        self.rnd = None
        self.reward_normalizer = None

        # policy / optimizer / transition buffer。
        self.policy = policy
        self.policy.to(self.device)
        self.storage = None
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.transition = RolloutStorage.Transition()

        self.num_learning_epochs = num_learning_epochs
        self.gradient_length = gradient_length
        self.mini_batch_size = int(mini_batch_size)
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm

        # flow matching 支持的监督损失类型。
        if loss_type == "mse":
            self.loss_fn = nn.functional.mse_loss
        elif loss_type == "huber":
            self.loss_fn = nn.functional.huber_loss
        else:
            raise ValueError(f"Unknown loss type: {loss_type}. Supported types are: mse, huber")

        self.flow_beta_alpha = flow_beta_alpha
        self.flow_beta_beta = flow_beta_beta
        self.dagger_beta_start = dagger_beta_start
        self.dagger_beta_end = dagger_beta_end
        self.dagger_beta_decay_steps = max(int(dagger_beta_decay_steps), 1)

        # TeacherBank 负责把 `motion_id` 路由到正确的 specialist teacher。
        teacher_bank_cfg = teacher_bank_cfg or {}
        self.teacher_bank = TeacherBank(device=self.device, **teacher_bank_cfg)
        self.num_updates = 0
        self.current_rollout_beta = self.dagger_beta_start

    @property
    def teacher_ready(self) -> bool:
        """给 runner 暴露统一的 teacher 就绪接口。"""
        return self.teacher_bank.teacher_ready

    def init_storage(
        self,
        training_type,
        num_envs,
        num_transitions_per_env,
        student_obs_shape,
        teacher_obs_shape,
        actions_shape,
    ):
        """初始化 rollout storage，接口与原 distillation 保持一致。"""
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            student_obs_shape,
            teacher_obs_shape,
            actions_shape,
            rnd_state_shape=None,
            use_l2c2=False,
            device=self.device,
        )

    def _teacher_obs_to_actions(self, teacher_obs: TensorDictBase) -> torch.Tensor:
        """把结构化 teacher 观测转换成 teacher action。"""
        teacher_keys = [key for key in teacher_obs.keys() if key != "motion_id"]
        if "motion_id" not in teacher_obs:
            raise KeyError("Teacher observation TensorDict must include a 'motion_id' key for routing.")

        teacher_inputs = _flatten_tensordict_keys(teacher_obs, teacher_keys)
        motion_ids = teacher_obs["motion_id"].flatten(teacher_obs.batch_dims).squeeze(-1).long()
        return self.teacher_bank.act(teacher_inputs, motion_ids)

    def _compute_rollout_beta(self) -> float:
        """计算当前更新步的 DAgger teacher rollout 概率。"""
        decay_progress = min(self.num_updates / self.dagger_beta_decay_steps, 1.0)
        return self.dagger_beta_start + decay_progress * (self.dagger_beta_end - self.dagger_beta_start)

    def act(self, obs, teacher_obs):
        """rollout 阶段同时计算 student action 和 teacher action。"""
        if not isinstance(teacher_obs, TensorDictBase):
            raise TypeError("FlowDistillation expects TensorDict teacher observations for teacher routing.")

        student_actions = self.policy.act(obs).detach()
        teacher_actions = self._teacher_obs_to_actions(teacher_obs).detach()

        self.current_rollout_beta = self._compute_rollout_beta()
        if self.current_rollout_beta > 0.0:
            # 按当前 beta 随机决定每个 env 这一步是否采用 teacher action。
            teacher_mask = (
                torch.rand(student_actions.shape[0], device=student_actions.device) < self.current_rollout_beta
            ).unsqueeze(-1)
            rollout_actions = torch.where(teacher_mask, teacher_actions, student_actions)
        else:
            rollout_actions = student_actions

        self.transition.actions = rollout_actions
        self.transition.privileged_actions = teacher_actions
        self.transition.observations = obs
        self.transition.privileged_observations = teacher_obs
        return rollout_actions

    def process_env_step(self, rewards, dones, infos):
        """把 rollout 结果写入 storage。"""
        self.transition.rewards = rewards
        self.transition.dones = dones
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def _sample_flow_timestep(self, batch_size: int, dtype: torch.dtype) -> torch.Tensor:
        """按 Beta 分布采样 flow timestep。"""
        beta_dist = torch.distributions.Beta(
            torch.tensor(self.flow_beta_alpha, device=self.device, dtype=dtype),
            torch.tensor(self.flow_beta_beta, device=self.device, dtype=dtype),
        )
        return beta_dist.sample((batch_size,)).unsqueeze(-1)

    def update(self):
        """执行一次 flow matching 参数更新。"""
        self.num_updates += 1
        mean_flow_loss = 0.0
        loss = torch.tensor(0.0, device=self.device)
        count = 0

        for _ in range(self.num_learning_epochs):
            for obs, _, _, privileged_actions, dones in self.storage.generator():
                batch_size = privileged_actions.shape[0]
                if self.mini_batch_size > 0 and self.mini_batch_size < batch_size:
                    mini_batch_ids = torch.randperm(batch_size, device=self.device).split(self.mini_batch_size)
                else:
                    mini_batch_ids = (torch.arange(batch_size, device=self.device),)

                for env_ids in mini_batch_ids:
                    obs_batch = obs[env_ids]
                    privileged_actions_batch = privileged_actions[env_ids]
                    dones_batch = dones[env_ids]
                    mini_batch_size = privileged_actions_batch.shape[0]

                    # 论文形式的 flow matching 路径：
                    # x_t = (1 - t) * a_expert + t * eps
                    # target = eps - a_expert
                    noise = torch.randn_like(privileged_actions_batch)
                    timestep = self._sample_flow_timestep(mini_batch_size, privileged_actions_batch.dtype)
                    noisy_actions = (1.0 - timestep) * privileged_actions_batch + timestep * noise
                    target_velocity = noise - privileged_actions_batch

                    predicted_velocity = self.policy.predict_velocity(obs_batch, noisy_actions, timestep)
                    flow_loss = self.loss_fn(predicted_velocity, target_velocity)

                    loss = loss + flow_loss
                    mean_flow_loss += flow_loss.item()
                    count += 1

                    if count % self.gradient_length == 0:
                        self.optimizer.zero_grad()
                        loss.backward()
                        if self.is_multi_gpu:
                            self.reduce_parameters()
                        if self.max_grad_norm is not None:
                            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                        self.optimizer.step()
                        loss = torch.tensor(0.0, device=self.device)

                    self.policy.reset(dones_batch.view(-1))

        if count % self.gradient_length != 0:
            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            if self.max_grad_norm is not None:
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

        mean_flow_loss /= max(count, 1)
        self.storage.clear()

        return {
            "flow_matching": mean_flow_loss,
            "teacher_beta": self.current_rollout_beta,
        }

    def broadcast_parameters(self):
        """多卡时从 rank 0 广播参数。"""
        model_params = [self.policy.state_dict()]
        torch.distributed.broadcast_object_list(model_params, src=0)
        self.policy.load_state_dict(model_params[0])

    def reduce_parameters(self):
        """多卡时收集并平均梯度。"""
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        offset = 0
        for param in self.policy.parameters():
            if param.grad is not None:
                numel = param.numel()
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                offset += numel
