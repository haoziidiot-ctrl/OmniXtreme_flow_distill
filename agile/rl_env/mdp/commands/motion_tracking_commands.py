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


from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from agile.common.motion_csv import MotionCsvConfig
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

from agile.common.motion_data import MotionData

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .motion_tracking_commands_cfg import MotionCommandCfg


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg
    _MOTION_TENSOR_NAMES = (
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
    )

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)

        # Robot body indices -- used to read robot.data.body_pos_w etc.
        self.body_indices = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )

        # NPZ body indices -- select tracked bodies from the motion file.
        if self.cfg.motion_body_names is not None:
            npz_body_indices = MotionData.build_body_indices(self.cfg.body_names, self.cfg.motion_body_names)
        else:
            npz_body_indices = self.body_indices.tolist()

        # Joint remap index -- reorder joints from motion-file order to robot order.
        joint_remap_idx = None
        if self.cfg.motion_joint_names is not None:
            joint_remap_idx = MotionData.build_joint_remap_idx(
                self.robot.data.joint_names, self.cfg.motion_joint_names, device=self.device
            )

        csv_config = MotionCsvConfig(
            fps=self.cfg.motion_csv_fps,
            position_scale=self.cfg.motion_csv_position_scale,
            angles_in_degrees=self.cfg.motion_csv_angles_in_degrees,
            rotation_order=self.cfg.motion_csv_rotation_order,
            cache_dir=self.cfg.motion_csv_cache_dir,
            mjcf_path=self.cfg.motion_csv_mjcf_path or None,
        )

        self.motion_paths = self._resolve_motion_paths()
        self.motions = [
            MotionData(
                motion_path,
                body_indices=npz_body_indices,
                joint_remap_idx=joint_remap_idx,
                device=self.device,
                csv_config=csv_config,
            )
            for motion_path in self.motion_paths
        ]
        self._validate_motion_shapes()
        self.num_motions = len(self.motions)
        self.motion_lengths = torch.tensor(
            [motion.time_step_total for motion in self.motions], dtype=torch.long, device=self.device
        )
        self.motion_offsets = torch.zeros(self.num_motions, dtype=torch.long, device=self.device)
        if self.num_motions > 1:
            self.motion_offsets[1:] = torch.cumsum(self.motion_lengths[:-1], dim=0)
        self._motion_tensors = self._pack_motion_tensors()
        # Backward-compatible alias used by the original single-clip code path and by some diagnostics.
        self.motion = self.motions[0]
        # Runtime access uses the packed tensors above.  Keep only the first
        # MotionData object for compatibility and release duplicated per-clip
        # tensor references to avoid doubling GPU memory for large motion banks.
        self.motions = [self.motion]

        self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        bin_width = 1 / (env.cfg.decimation * env.cfg.sim.dt)
        self.bin_counts = [max(int(length.item() // bin_width) + 1, 1) for length in self.motion_lengths]
        self.bin_failed_counts = [
            torch.zeros(bin_count, dtype=torch.float, device=self.device) for bin_count in self.bin_counts
        ]
        self._current_bin_failed_counts = [
            torch.zeros(bin_count, dtype=torch.float, device=self.device) for bin_count in self.bin_counts
        ]
        # Backward-compatible aliases for the first clip.
        self.bin_count = self.bin_counts[0]
        self.bin_failed_count = self.bin_failed_counts[0]
        self._current_bin_failed = self._current_bin_failed_counts[0]
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)], device=self.device
        )
        self.kernel = self.kernel / self.kernel.sum()

        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["motion_id"] = torch.zeros(self.num_envs, device=self.device)

    def _resolve_motion_paths(self) -> list[str]:
        motion_paths: list[str] = []
        if self.cfg.motion_dir:
            motion_dir = Path(self.cfg.motion_dir).expanduser()
            if not motion_dir.is_dir():
                raise FileNotFoundError(f"Motion directory does not exist: {motion_dir}")
            npz_paths = sorted(motion_dir.glob("*.npz"))
            csv_paths = [path for path in sorted(motion_dir.glob("*.csv")) if path.name != "class_mapping.csv"]
            if npz_paths:
                motion_paths.extend(str(path) for path in npz_paths)
            elif csv_paths:
                motion_paths.extend(str(path) for path in csv_paths)

        if self.cfg.motion_files:
            motion_paths.extend(self.cfg.motion_files)

        if not motion_paths and self.cfg.motion_file:
            motion_paths.append(self.cfg.motion_file)

        if not motion_paths:
            raise ValueError("No motion files configured. Set motion_file, motion_dir, or motion_files.")

        missing_paths = [path for path in motion_paths if not Path(path).expanduser().is_file()]
        if missing_paths:
            raise FileNotFoundError(f"Invalid motion file path(s): {missing_paths}")

        return [str(Path(path).expanduser()) for path in motion_paths]

    def _validate_motion_shapes(self) -> None:
        reference = self.motions[0]
        expected_shapes = {
            "joint_pos": reference.joint_pos.shape[1:],
            "joint_vel": reference.joint_vel.shape[1:],
            "body_pos_w": reference.body_pos_w.shape[1:],
            "body_quat_w": reference.body_quat_w.shape[1:],
            "body_lin_vel_w": reference.body_lin_vel_w.shape[1:],
            "body_ang_vel_w": reference.body_ang_vel_w.shape[1:],
        }
        for motion_path, motion in zip(self.motion_paths[1:], self.motions[1:], strict=True):
            actual_shapes = {
                "joint_pos": motion.joint_pos.shape[1:],
                "joint_vel": motion.joint_vel.shape[1:],
                "body_pos_w": motion.body_pos_w.shape[1:],
                "body_quat_w": motion.body_quat_w.shape[1:],
                "body_lin_vel_w": motion.body_lin_vel_w.shape[1:],
                "body_ang_vel_w": motion.body_ang_vel_w.shape[1:],
            }
            if actual_shapes != expected_shapes:
                raise ValueError(
                    f"Motion file has incompatible tensor shapes: {motion_path}. "
                    f"Expected {expected_shapes}, got {actual_shapes}."
                )

    def _pack_motion_tensors(self) -> dict[str, torch.Tensor]:
        return {
            tensor_name: torch.cat([getattr(motion, tensor_name) for motion in self.motions], dim=0)
            for tensor_name in self._MOTION_TENSOR_NAMES
        }

    def _gather_motion_tensor(self, tensor_name: str) -> torch.Tensor:
        frame_ids = self.motion_offsets[self.motion_ids] + self.time_steps
        return self._motion_tensors[tensor_name][frame_ids]

    def _as_env_ids_tensor(self, env_ids: Sequence[int]) -> torch.Tensor:
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long)
        return torch.tensor(env_ids, dtype=torch.long, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self._gather_motion_tensor("joint_pos")

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._gather_motion_tensor("joint_vel")

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._gather_motion_tensor("body_pos_w") + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._gather_motion_tensor("body_quat_w")

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._gather_motion_tensor("body_lin_vel_w")

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._gather_motion_tensor("body_ang_vel_w")

    @property
    def command_anchor_pos_w(self) -> torch.Tensor:
        return self._gather_motion_tensor("body_pos_w")[:, self.motion_anchor_body_index] + self._env.scene.env_origins

    @property
    def command_anchor_quat_w(self) -> torch.Tensor:
        return self._gather_motion_tensor("body_quat_w")[:, self.motion_anchor_body_index]

    @property
    def command_anchor_lin_vel_w(self) -> torch.Tensor:
        return self._gather_motion_tensor("body_lin_vel_w")[:, self.motion_anchor_body_index]

    @property
    def command_anchor_ang_vel_w(self) -> torch.Tensor:
        return self._gather_motion_tensor("body_ang_vel_w")[:, self.motion_anchor_body_index]

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.body_indices]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.body_indices]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.body_indices]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.body_indices]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.robot_anchor_body_index]

    def _update_metrics(self) -> None:
        self.metrics["error_anchor_pos"] = torch.norm(self.command_anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.command_anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(
            self.command_anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1
        )
        self.metrics["error_anchor_ang_vel"] = torch.norm(
            self.command_anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1
        )

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(
            dim=-1
        )

        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(
            dim=-1
        )

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

    def _adaptive_sampling(self, env_ids: Sequence[int]) -> None:
        env_ids = self._as_env_ids_tensor(env_ids)
        if env_ids.numel() == 0:
            return

        episode_failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(episode_failed):
            failed_env_ids = env_ids[episode_failed]
            failed_motion_ids = self.motion_ids[failed_env_ids]
            for motion_id in torch.unique(failed_motion_ids).tolist():
                motion_failed_env_ids = failed_env_ids[failed_motion_ids == motion_id]
                bin_count = self.bin_counts[motion_id]
                motion_length = max(int(self.motion_lengths[motion_id].item()), 1)
                current_bin_index = torch.clamp(
                    (self.time_steps[motion_failed_env_ids] * bin_count) // motion_length,
                    0,
                    bin_count - 1,
                )
                self._current_bin_failed_counts[motion_id] += torch.bincount(
                    current_bin_index, minlength=bin_count
                ).to(self.device)

        sampled_motion_ids = torch.randint(self.num_motions, (env_ids.numel(),), device=self.device)
        self.motion_ids[env_ids] = sampled_motion_ids

        for motion_id in torch.unique(sampled_motion_ids).tolist():
            motion_env_ids = env_ids[sampled_motion_ids == motion_id]
            bin_count = self.bin_counts[motion_id]
            motion_length = self.motion_lengths[motion_id]

            sampling_probabilities = self.bin_failed_counts[motion_id] + self.cfg.adaptive_uniform_ratio / float(
                bin_count
            )
            sampling_probabilities = torch.nn.functional.pad(
                sampling_probabilities.unsqueeze(0).unsqueeze(0),
                (0, self.cfg.adaptive_kernel_size - 1),  # Non-causal kernel
                mode="replicate",
            )
            sampling_probabilities = torch.nn.functional.conv1d(
                sampling_probabilities, self.kernel.view(1, 1, -1)
            ).view(-1)
            sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()

            sampled_bins = torch.multinomial(sampling_probabilities, motion_env_ids.numel(), replacement=True)
            self.time_steps[motion_env_ids] = (
                (sampled_bins + sample_uniform(0.0, 1.0, (motion_env_ids.numel(),), device=self.device))
                / bin_count
                * (motion_length - 1)
            ).long()

            h = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
            h_norm = h / max(math.log(bin_count), 1e-12)
            pmax, imax = sampling_probabilities.max(dim=0)
            self.metrics["sampling_entropy"][motion_env_ids] = h_norm
            self.metrics["sampling_top1_prob"][motion_env_ids] = pmax
            self.metrics["sampling_top1_bin"][motion_env_ids] = imax.float() / bin_count
            self.metrics["motion_id"][motion_env_ids] = float(motion_id)

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        if len(env_ids) == 0:
            return
        env_ids = self._as_env_ids_tensor(env_ids)
        self._adaptive_sampling(env_ids)

        root_pos = self.body_pos_w[:, 0].clone()
        root_ori = self.body_quat_w[:, 0].clone()
        root_lin_vel = self.body_lin_vel_w[:, 0].clone()
        root_ang_vel = self.body_ang_vel_w[:, 0].clone()

        range_list = [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_pos[env_ids] += rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        root_ori[env_ids] = quat_mul(orientations_delta, root_ori[env_ids])
        range_list = [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_lin_vel[env_ids] += rand_samples[:, :3]
        root_ang_vel[env_ids] += rand_samples[:, 3:]

        joint_pos = self.joint_pos.clone()
        joint_vel = self.joint_vel.clone()

        joint_pos += sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos[env_ids] = torch.clip(
            joint_pos[env_ids], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1]
        )
        self.robot.write_joint_state_to_sim(joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1),
            env_ids=env_ids,
        )

    def _update_command(self) -> None:
        self.time_steps += 1
        motion_lengths = self.motion_lengths[self.motion_ids]
        env_ids = torch.where(self.time_steps >= motion_lengths)[0]
        self._resample_command(env_ids)

        anchor_pos_w_repeat = self.command_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_repeat = self.command_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)

        delta_pos_w = robot_anchor_pos_w_repeat
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat)

        for motion_id in range(self.num_motions):
            self.bin_failed_counts[motion_id].mul_(1 - self.cfg.adaptive_alpha).add_(
                self._current_bin_failed_counts[motion_id], alpha=self.cfg.adaptive_alpha
            )
            self._current_bin_failed_counts[motion_id].zero_()

    def _set_debug_vis_impl(self, debug_vis: bool) -> None:
        if debug_vis:
            if not hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/current/anchor")
                )
                self.goal_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/anchor")
                )

                self.current_body_visualizers = []
                self.goal_body_visualizers = []
                for name in self.cfg.body_names:
                    self.current_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/current/" + name)
                        )
                    )
                    self.goal_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/" + name)
                        )
                    )

            self.current_anchor_visualizer.set_visibility(True)
            self.goal_anchor_visualizer.set_visibility(True)
            for i in range(len(self.cfg.body_names)):
                self.current_body_visualizers[i].set_visibility(True)
                self.goal_body_visualizers[i].set_visibility(True)

        else:
            if hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer.set_visibility(False)
                self.goal_anchor_visualizer.set_visibility(False)
                for i in range(len(self.cfg.body_names)):
                    self.current_body_visualizers[i].set_visibility(False)
                    self.goal_body_visualizers[i].set_visibility(False)

    def _debug_vis_callback(self, _event: object) -> None:
        if not self.robot.is_initialized:
            return

        self.current_anchor_visualizer.visualize(self.robot_anchor_pos_w, self.robot_anchor_quat_w)
        self.goal_anchor_visualizer.visualize(self.command_anchor_pos_w, self.command_anchor_quat_w)

        for i in range(len(self.cfg.body_names)):
            self.current_body_visualizers[i].visualize(self.robot_body_pos_w[:, i], self.robot_body_quat_w[:, i])
            self.goal_body_visualizers[i].visualize(self.body_pos_relative_w[:, i], self.body_quat_relative_w[:, i])
