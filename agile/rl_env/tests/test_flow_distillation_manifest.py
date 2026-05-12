# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import torch

from agile.common.teacher_manifest import resolve_motion_files_from_manifest

# 这个测试文件专门验证第二阶段的 manifest / TeacherBank 基础设施。
# 它刻意不直接 import 整个 rsl_rl.modules 包，
# 这样可以避开 tensordict / Isaac 相关依赖，保持测试足够轻量。

_TEACHER_BANK_PATH = Path(__file__).resolve().parents[2] / "algorithms" / "rsl_rl" / "rsl_rl" / "modules" / "teacher_bank.py"
_TEACHER_BANK_SPEC = importlib.util.spec_from_file_location("flow_teacher_bank_test_module", _TEACHER_BANK_PATH)
if _TEACHER_BANK_SPEC is None or _TEACHER_BANK_SPEC.loader is None:
    raise RuntimeError(f"Could not load TeacherBank module from {_TEACHER_BANK_PATH}")
_TEACHER_BANK_MODULE = importlib.util.module_from_spec(_TEACHER_BANK_SPEC)
_TEACHER_BANK_SPEC.loader.exec_module(_TEACHER_BANK_MODULE)
TeacherBank = _TEACHER_BANK_MODULE.TeacherBank


class _DummyTeacher(torch.nn.Module):
    """一个最小 teacher stub，用来验证路由是否正确。"""

    def __init__(self, bias: float):
        super().__init__()
        self.bias = bias

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return obs[:, :2] + self.bias


class TestFlowDistillationManifest(unittest.TestCase):
    """验证 manifest 顺序和 TeacherBank 路由逻辑。"""

    def setUp(self):
        self.motion_files: list[str] = []
        self.teacher_files: list[str] = []

        # 创建 3 个假的 motion 文件。
        for _ in range(3):
            motion = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
            motion.close()
            self.motion_files.append(motion.name)

        # 创建 2 个假的 teacher pt，其中前两个 motion 共享同一个 teacher。
        for bias in (1.0, 5.0):
            teacher = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
            teacher.close()
            scripted = torch.jit.script(_DummyTeacher(bias))
            scripted.save(teacher.name)
            self.teacher_files.append(teacher.name)

        manifest = [
            {
                "motion_file": self.motion_files[0],
                "teacher_pt": self.teacher_files[0],
                "specialist_name": "walk",
            },
            {
                "motion_file": self.motion_files[1],
                "teacher_pt": self.teacher_files[0],
                "specialist_name": "walk",
            },
            {
                "motion_file": self.motion_files[2],
                "teacher_pt": self.teacher_files[1],
                "specialist_name": "run",
            },
        ]

        self.manifest_file = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        with open(self.manifest_file.name, "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        self.manifest_file.close()

    def tearDown(self):
        os.unlink(self.manifest_file.name)
        for path in self.motion_files + self.teacher_files:
            os.unlink(path)

    def test_resolve_motion_files_preserves_manifest_order(self):
        """manifest 中 motion 的顺序必须被完整保留下来。"""
        motion_files = resolve_motion_files_from_manifest(self.manifest_file.name)
        self.assertEqual(motion_files, self.motion_files)

    def test_teacher_bank_routes_motion_ids_to_specialists(self):
        """不同 motion_id 应该被正确路由到对应 specialist teacher。"""
        teacher_bank = TeacherBank(manifest_path=self.manifest_file.name, device="cpu")
        self.assertTrue(teacher_bank.teacher_ready)
        self.assertEqual(len(teacher_bank.teacher_paths), 2)

        teacher_obs = torch.tensor(
            [
                [0.0, 1.0, 9.0],
                [2.0, 3.0, 8.0],
                [4.0, 5.0, 7.0],
            ],
            dtype=torch.float32,
        )
        motion_ids = torch.tensor([0, 2, 1], dtype=torch.long)

        actions = teacher_bank.act(teacher_obs, motion_ids)
        expected = torch.tensor(
            [
                [1.0, 2.0],
                [7.0, 8.0],
                [5.0, 6.0],
            ],
            dtype=torch.float32,
        )
        torch.testing.assert_close(actions, expected)
