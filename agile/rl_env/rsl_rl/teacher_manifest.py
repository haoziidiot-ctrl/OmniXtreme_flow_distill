# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# 这个文件只是一个轻量转发层。
# 真正的 manifest 逻辑放在 `agile.common.teacher_manifest`，
# 这样单元测试就可以在不依赖 Isaac/RL 包初始化的情况下直接复用。

from agile.common.teacher_manifest import *  # noqa: F401, F403
