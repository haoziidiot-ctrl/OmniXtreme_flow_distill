# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math

import torch
import torch.nn as nn
from tensordict.tensordict import TensorDict

# 这个文件实现第二阶段 student policy 的主体网络。
# 整体结构对应 OmniXtreme 风格的 flow policy：
# 1. 从结构化观测里拆出 command / 当前 proprio / history；
# 2. 用 MLP 先把不同类型观测映射成 token；
# 3. 用 Transformer encoder 编码，再池化成状态向量；
# 4. 把状态向量、noisy action、time embedding 一起送进 flow head；
# 5. 在推理时通过 Euler 积分从噪声逐步采样动作。


def _build_mlp(input_dim: int, hidden_dims: list[int], output_dim: int) -> nn.Sequential:
    """构建简单的 ReLU MLP。"""
    layers: list[nn.Module] = []
    in_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.ReLU())
        in_dim = hidden_dim
    layers.append(nn.Linear(in_dim, output_dim))
    return nn.Sequential(*layers)


class SinusoidalTimeEmbedding(nn.Module):
    """给 flow timestep 生成正弦时间嵌入。"""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1:
            t = t.unsqueeze(-1)

        half_dim = self.embedding_dim // 2
        exponent = -math.log(10_000.0) * torch.arange(half_dim, device=t.device, dtype=t.dtype) / max(half_dim - 1, 1)
        frequencies = torch.exp(exponent)
        angles = t * frequencies.unsqueeze(0)
        embedding = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if self.embedding_dim % 2 == 1:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding


class FlowMatchingActor(nn.Module):
    """真正执行 flow matching 前向与采样的 actor。"""

    def __init__(
        self,
        observation_template: TensorDict,
        num_actions: int,
        *,
        token_mlp_hidden_dims: list[int],
        token_dim: int,
        transformer_num_layers: int,
        transformer_num_heads: int,
        transformer_ff_dim: int,
        transformer_dropout: float,
        history_length: int,
        state_embedding_dim: int,
        time_embedding_dim: int,
        flow_head_hidden_dims: list[int],
        action_sampling_steps: int,
    ):
        super().__init__()

        if not isinstance(observation_template, TensorDict):
            raise TypeError("FlowMatchingActor expects TensorDict policy observations.")

        # 基本动作/历史设置。
        self.num_actions = num_actions
        self.history_length = history_length
        self.action_sampling_steps = action_sampling_steps

        # 记录观测模板的键、shape 和每项元素数，
        # 这样后面既能处理 TensorDict，也能在导出时处理 flatten 后的输入。
        self.obs_keys = list(observation_template.keys())
        self.obs_key_shapes = {key: tuple(observation_template[key].shape) for key in self.obs_keys}
        self.obs_key_numels = {key: int(math.prod(shape)) for key, shape in self.obs_key_shapes.items()}

        # 根据观测命名约定，识别“command 类”和“real proprio 类”观测。
        self.command_keys, self.real_keys = self._resolve_observation_layout(observation_template)
        self.command_dim = sum(self.obs_key_shapes[key][-1] for key in self.command_keys)
        self.real_dim = sum(self.obs_key_shapes[key][-1] for key in self.real_keys)

        # 不同类型 token 各自有独立的预处理 MLP。
        self.command_encoder = _build_mlp(self.command_dim, token_mlp_hidden_dims, token_dim)
        self.real_encoder = _build_mlp(self.real_dim, token_mlp_hidden_dims, token_dim)
        self.history_encoder = _build_mlp(self.real_dim, token_mlp_hidden_dims, token_dim)

        # Transformer 负责融合 command token、当前 proprio token 和 history tokens。
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=transformer_num_heads,
            dim_feedforward=transformer_ff_dim,
            dropout=transformer_dropout,
            activation="relu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_num_layers)
        self.position_embedding = nn.Parameter(torch.zeros(history_length + 2, token_dim))
        self.token_norm = nn.LayerNorm(token_dim)
        self.state_projection = nn.Linear(token_dim, state_embedding_dim)

        # flow head 接收状态向量、当前 noisy action 和时间嵌入。
        self.action_projection = nn.Linear(num_actions, state_embedding_dim)
        self.time_embedding = SinusoidalTimeEmbedding(time_embedding_dim)
        self.flow_head = _build_mlp(
            state_embedding_dim + state_embedding_dim + time_embedding_dim,
            flow_head_hidden_dims,
            num_actions,
        )

        self.forward = self._forward_dict

    @staticmethod
    def _resolve_observation_layout(observation_template: TensorDict) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """从观测模板里识别 command / real proprio 的拆分方式。"""
        if "command_obs" in observation_template and "real_obs" in observation_template:
            return ("command_obs",), ("real_obs",)

        command_keys = ("command", "motion_anchor_ori_b")
        real_keys = ("base_ang_vel", "joint_pos", "joint_vel", "actions")
        missing_keys = [key for key in (*command_keys, *real_keys) if key not in observation_template]
        if missing_keys:
            raise KeyError(
                "FlowMatchingActor could not infer the observation layout. "
                f"Missing required keys: {missing_keys}."
        )
        return command_keys, real_keys

    def _reshape_history_tensor(self, value: torch.Tensor, key: str) -> torch.Tensor:
        """把不同 rank 的观测统一整理成 `[B, H, D]` 形式。"""
        expected_shape = self.obs_key_shapes[key]
        expected_history = expected_shape[-2] if len(expected_shape) > 1 else 1
        expected_dim = expected_shape[-1]

        if value.dim() == 1:
            if expected_history != 1:
                raise ValueError(f"Observation key '{key}' is missing the expected history dimension.")
            return value.view(1, 1, expected_dim)
        if value.dim() == 2:
            if expected_history == 1:
                return value.unsqueeze(-2)
            if tuple(value.shape) == expected_shape:
                return value.unsqueeze(0)
            raise ValueError(f"Observation key '{key}' has incompatible shape {tuple(value.shape)}.")
        if value.dim() == 3:
            return value
        raise ValueError(f"Observation key '{key}' has unsupported rank {value.dim()}.")

    def _assemble_observation_stream(self, observation_source, keys: tuple[str, ...]) -> torch.Tensor:
        """把一组观测键拼成一条连续的 history stream。"""
        parts = [self._reshape_history_tensor(observation_source[key], key) for key in keys]
        return torch.cat(parts, dim=-1)

    def _encode_observation(self, observation_source) -> tuple[torch.Tensor, torch.Tensor]:
        """把结构化观测编码成 flow head 使用的 state embedding。"""
        command_history = self._assemble_observation_stream(observation_source, self.command_keys)
        real_history = self._assemble_observation_stream(observation_source, self.real_keys)

        if command_history.shape[1] != self.history_length or real_history.shape[1] != self.history_length:
            raise ValueError(
                f"FlowMatchingActor expected history length {self.history_length}, "
                f"got command={command_history.shape[1]}, real={real_history.shape[1]}."
            )

        current_command = command_history[:, -1]
        current_real = real_history[:, -1]

        # token 顺序固定为：
        # 1 个 command token + 1 个当前 proprio token + H 个 history token。
        command_token = self.command_encoder(current_command).unsqueeze(1)
        real_token = self.real_encoder(current_real).unsqueeze(1)
        history_tokens = self.history_encoder(real_history.reshape(-1, self.real_dim)).view(
            real_history.shape[0], self.history_length, -1
        )

        tokens = torch.cat([command_token, real_token, history_tokens], dim=1)
        tokens = tokens + self.position_embedding[: tokens.shape[1]].unsqueeze(0)
        encoded_tokens = self.transformer(tokens)
        encoded_tokens = self.token_norm(encoded_tokens)
        state_embedding = self.state_projection(encoded_tokens.mean(dim=1))
        return state_embedding, real_history

    def _predict_velocity_from_source(
        self,
        observation_source,
        noisy_action: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        """给定观测、noisy action 和时间步，预测 flow velocity。"""
        state_embedding, _ = self._encode_observation(observation_source)
        action_embedding = self.action_projection(noisy_action)
        time_embedding = self.time_embedding(timestep)
        return self.flow_head(torch.cat([state_embedding, action_embedding, time_embedding], dim=-1))

    def _unflatten_observation(self, flat_obs: torch.Tensor) -> dict[str, torch.Tensor]:
        """把导出时的扁平输入还原成按键分组的观测字典。"""
        if flat_obs.dim() == 1:
            flat_obs = flat_obs.unsqueeze(0)

        offset = 0
        observation = {}
        for key in self.obs_keys:
            numel = self.obs_key_numels[key]
            shape = self.obs_key_shapes[key]
            observation[key] = flat_obs[:, offset : offset + numel].view(flat_obs.shape[0], *shape)
            offset += numel
        return observation

    def _sample_actions_from_source(self, observation_source) -> torch.Tensor:
        """从标准高斯噪声出发，用 Euler 积分逐步采样动作。"""
        state_embedding, _ = self._encode_observation(observation_source)
        batch_size = state_embedding.shape[0]
        dtype = state_embedding.dtype
        device = state_embedding.device

        actions = torch.randn(batch_size, self.num_actions, dtype=dtype, device=device)
        time_grid = torch.linspace(1.0, 0.0, self.action_sampling_steps + 1, dtype=dtype, device=device)
        for step in range(self.action_sampling_steps):
            # 从噪声端往 expert action 端积分。
            timestep = torch.full((batch_size, 1), time_grid[step], dtype=dtype, device=device)
            velocity = self._predict_velocity_from_source(observation_source, actions, timestep)
            dt = time_grid[step + 1] - time_grid[step]
            actions = actions + dt * velocity
        return actions

    @torch.jit.ignore
    def predict_velocity(self, observations: TensorDict, noisy_action: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """训练时显式调用的 velocity 预测接口。"""
        return self._predict_velocity_from_source(observations, noisy_action, timestep)

    def _forward_flat(self, flat_obs: torch.Tensor) -> torch.Tensor:
        """导出/部署时处理 flatten 输入的前向。"""
        single_input = flat_obs.dim() == 1
        observation = self._unflatten_observation(flat_obs)
        actions = self._sample_actions_from_source(observation)
        return actions.squeeze(0) if single_input else actions

    @torch.jit.ignore
    def _forward_dict(self, observations: TensorDict) -> torch.Tensor:
        """训练时处理 TensorDict 输入的前向。"""
        return self._sample_actions_from_source(observations)


class FlowMatchingTransformerPolicy(nn.Module):
    """给现有 runner 使用的 flow student policy 包装层。"""

    is_recurrent = False

    def __init__(
        self,
        num_student_obs,
        num_teacher_obs,
        num_actions,
        *,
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
        **kwargs,
    ):
        if kwargs:
            print(
                "FlowMatchingTransformerPolicy.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()

        if not isinstance(num_student_obs, TensorDict):
            raise TypeError("FlowMatchingTransformerPolicy requires TensorDict policy observations.")

        # 这里不再把 teacher 挂在 policy 内部；
        # 第二阶段 teacher 由 TeacherBank 独立管理。
        self.loaded_teacher = False
        self.num_actions = num_actions
        self.actor = FlowMatchingActor(
            num_student_obs,
            num_actions,
            token_mlp_hidden_dims=token_mlp_hidden_dims,
            token_dim=token_dim,
            transformer_num_layers=transformer_num_layers,
            transformer_num_heads=transformer_num_heads,
            transformer_ff_dim=transformer_ff_dim,
            transformer_dropout=transformer_dropout,
            history_length=history_length,
            state_embedding_dim=state_embedding_dim,
            time_embedding_dim=time_embedding_dim,
            flow_head_hidden_dims=flow_head_hidden_dims,
            action_sampling_steps=action_sampling_steps,
        )

        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self._last_action: torch.Tensor | None = None

        print(f"Flow actor: {self.actor}")

    def reset(self, dones=None, hidden_states=None):
        """兼容 runner 接口；当前 policy 不维护 recurrent 状态。"""
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self._last_action

    @property
    def action_std(self):
        """提供给 runner 记录日志使用的噪声标准差。"""
        if self._last_action is None:
            return self.std.unsqueeze(0)
        return self.std.unsqueeze(0).expand_as(self._last_action)

    @property
    def entropy(self):
        """兼容现有 runner；这里不显式建概率分布。"""
        return torch.zeros(1, device=self.std.device)

    def act(self, observations):
        """rollout 时采样动作。"""
        actions = self.actor(observations)
        self._last_action = actions
        return actions

    def act_inference(self, observations):
        """推理接口，复用 actor 的采样逻辑。"""
        return self.actor(observations)

    def predict_velocity(self, observations, noisy_action: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """训练阶段调用的 flow velocity 接口。"""
        return self.actor.predict_velocity(observations, noisy_action, timestep)

    def load_state_dict(self, state_dict, strict=True):
        """恢复 student 参数；返回 True 以兼容 runner 的恢复逻辑。"""
        super().load_state_dict(state_dict, strict=strict)
        return True

    def get_hidden_states(self):
        return None

    def detach_hidden_states(self, dones=None):
        pass
