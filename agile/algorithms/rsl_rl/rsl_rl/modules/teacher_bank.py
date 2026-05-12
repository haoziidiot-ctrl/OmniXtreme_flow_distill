# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from agile.common.teacher_manifest import load_teacher_manifest_entries

# 这个文件实现第二阶段的 TeacherBank。
# 它的职责是：
# 1. 读取 manifest；
# 2. 去重并加载所有 specialist 的 TorchScript teacher；
# 3. 在 batch 维度上根据 `motion_id` 把样本路由到正确的 teacher。


class TeacherBank(nn.Module):
    """把每个 motion clip 路由到对应 specialist teacher 的模块。"""

    def __init__(
        self,
        *,
        manifest_path: str | None = None,
        motion_file_key: str = "motion_file",
        teacher_path_key: str = "teacher_pt",
        allow_missing_teachers: bool = False,
        device: str | torch.device = "cpu",
    ):
        super().__init__()

        # 这些字段控制 manifest 中“哪一列是 motion，哪一列是 teacher”。
        self.device = torch.device(device)
        self.motion_file_key = motion_file_key
        self.teacher_path_key = teacher_path_key
        self.allow_missing_teachers = allow_missing_teachers
        self.manifest_path = manifest_path

        # entries 保留 manifest 的逐条记录；
        # motion_files 保留按顺序展开后的 clip 列表。
        self.entries = load_teacher_manifest_entries(manifest_path, motion_file_key=motion_file_key)
        self.motion_files = [entry[motion_file_key] for entry in self.entries]

        # teacher_paths / teachers 只存去重后的 teacher；
        # motion_id_to_teacher_index 负责把每个 motion_id 映射到 teacher 下标。
        self.teacher_paths: list[str] = []
        self.motion_id_to_teacher_index: list[int] = []
        self.teachers = nn.ModuleList()

        self.loaded_teacher = False

        if self.entries:
            self._load_teachers()
        else:
            self.register_buffer(
                "motion_id_to_teacher_index_tensor",
                torch.empty(0, dtype=torch.long, device=self.device),
                persistent=False,
            )

    def _load_teachers(self) -> None:
        """根据 manifest 加载 teacher，并建立 motion_id 到 teacher 的映射。"""
        teacher_index_by_path: dict[str, int] = {}

        for index, entry in enumerate(self.entries):
            if self.teacher_path_key not in entry:
                raise ValueError(f"Manifest entry {index} is missing required key '{self.teacher_path_key}'.")

            teacher_path = Path(entry[self.teacher_path_key]).expanduser()
            if not teacher_path.is_file():
                if self.allow_missing_teachers:
                    self.motion_id_to_teacher_index.append(-1)
                    continue
                raise FileNotFoundError(f"Manifest entry {index} references missing teacher policy: {teacher_path}")

            teacher_path_str = str(teacher_path)
            if teacher_path_str not in teacher_index_by_path:
                teacher = torch.jit.load(teacher_path_str, map_location=self.device)
                teacher.eval()
                teacher_index_by_path[teacher_path_str] = len(self.teacher_paths)
                self.teacher_paths.append(teacher_path_str)
                self.teachers.append(teacher)

            self.motion_id_to_teacher_index.append(teacher_index_by_path[teacher_path_str])

        self.register_buffer(
            "motion_id_to_teacher_index_tensor",
            torch.tensor(self.motion_id_to_teacher_index, dtype=torch.long, device=self.device),
            persistent=False,
        )
        self.loaded_teacher = bool(self.motion_id_to_teacher_index) and all(
            teacher_index >= 0 for teacher_index in self.motion_id_to_teacher_index
        )

    @property
    def teacher_ready(self) -> bool:
        """给 runner 一个统一的 teacher 就绪检查接口。"""
        return self.loaded_teacher

    def act(self, teacher_obs: torch.Tensor, motion_ids: torch.Tensor) -> torch.Tensor:
        """按 motion_id 路由 teacher，并返回整批 teacher action。"""

        if not self.loaded_teacher:
            raise RuntimeError("TeacherBank is not ready. Provide a manifest with valid teacher checkpoints first.")

        motion_ids = motion_ids.to(device=self.device, dtype=torch.long).view(-1)
        teacher_obs = teacher_obs.to(self.device)

        if motion_ids.numel() != teacher_obs.shape[0]:
            raise ValueError(
                f"Teacher batch size mismatch: got {teacher_obs.shape[0]} observations and {motion_ids.numel()} motion ids."
            )
        if motion_ids.numel() == 0:
            raise ValueError("TeacherBank received an empty batch.")
        if motion_ids.min().item() < 0 or motion_ids.max().item() >= len(self.motion_id_to_teacher_index):
            raise IndexError("Motion ids are out of range for the loaded teacher manifest.")

        teacher_indices = self.motion_id_to_teacher_index_tensor[motion_ids]
        if (teacher_indices < 0).any():
            raise RuntimeError("Some motion ids map to missing teachers. Complete the manifest before training.")

        output_actions: torch.Tensor | None = None
        # 先按 teacher 分组，再分别调用对应 TorchScript teacher，
        # 最后把结果 scatter 回原 batch 顺序。
        for teacher_index in torch.unique(teacher_indices).tolist():
            env_ids = torch.where(teacher_indices == teacher_index)[0]
            teacher_actions = self.teachers[teacher_index](teacher_obs[env_ids])
            if output_actions is None:
                output_actions = teacher_actions.new_empty((teacher_obs.shape[0], teacher_actions.shape[-1]))
            output_actions[env_ids] = teacher_actions

        if output_actions is None:
            raise RuntimeError("TeacherBank failed to produce teacher actions.")
        return output_actions
