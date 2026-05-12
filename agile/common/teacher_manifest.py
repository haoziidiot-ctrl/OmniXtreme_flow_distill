# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

# 这个文件提供第二阶段蒸馏要用的 manifest 工具。
# 作用很单一：
# 1. 读取一个固定顺序的 JSON manifest；
# 2. 把里面的 motion 文件路径标准化；
# 3. 给环境侧导出稳定的 motion_files 列表。
# 这样第二阶段就不再依赖扫目录的顺序，而是由 manifest 显式固定
# `motion_id -> motion_file -> teacher_pt` 的对应关系。


def load_teacher_manifest_entries(
    manifest_path: str | Path | None,
    *,
    motion_file_key: str = "motion_file",
    validate_motion_files: bool = True,
) -> list[dict]:
    """读取 teacher manifest，并把其中的 motion 路径规范化。"""

    if manifest_path is None:
        return []

    manifest_path = Path(manifest_path).expanduser()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Teacher manifest does not exist: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        entries = json.load(f)

    if not isinstance(entries, list):
        raise ValueError(f"Teacher manifest must be a JSON list, got {type(entries).__name__}.")

    normalized_entries: list[dict] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry {index} must be a JSON object, got {type(entry).__name__}.")
        if motion_file_key not in entry:
            raise ValueError(f"Manifest entry {index} is missing required key '{motion_file_key}'.")

        motion_file = Path(entry[motion_file_key]).expanduser()
        if validate_motion_files and not motion_file.is_file():
            raise FileNotFoundError(f"Manifest entry {index} references missing motion file: {motion_file}")

        normalized_entry = dict(entry)
        normalized_entry[motion_file_key] = str(motion_file)
        normalized_entries.append(normalized_entry)

    return normalized_entries


def resolve_motion_files_from_manifest(
    manifest_path: str | Path | None,
    *,
    motion_file_key: str = "motion_file",
) -> list[str]:
    """从 manifest 中提取有序的 motion 文件列表。"""

    entries = load_teacher_manifest_entries(manifest_path, motion_file_key=motion_file_key)
    return [entry[motion_file_key] for entry in entries]
