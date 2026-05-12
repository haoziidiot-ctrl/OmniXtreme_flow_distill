#!/usr/bin/env python3
"""Check tracking NPZ motion datasets for shape, naming, and numeric issues."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


MOTION_KEYS = (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion_dir", type=str, help="Directory containing tracking NPZ files")
    parser.add_argument("--max-joint-step", type=float, default=0.6, help="Warn above this per-frame joint delta")
    parser.add_argument("--max-joint-vel", type=float, default=25.0, help="Warn above this absolute joint velocity")
    parser.add_argument("--top-k", type=int, default=10, help="Number of largest offenders to print")
    return parser


def main() -> None:
    args = _build_argparser().parse_args()
    motion_dir = Path(args.motion_dir).expanduser()
    files = sorted(motion_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No NPZ files found in {motion_dir}")

    shape_counts = {key: {} for key in MOTION_KEYS}
    fps_counts: dict[float, int] = {}
    frames: list[int] = []
    nonfinite: list[tuple[str, str]] = []
    quat_norm_errors: list[float] = []
    joint_names_ref: list[str] | None = None
    body_names_ref: list[str] | None = None
    joint_name_mismatches: list[str] = []
    body_name_mismatches: list[str] = []
    joint_step_records: list[tuple[float, str]] = []
    joint_vel_records: list[tuple[float, str]] = []
    root_z_records: list[tuple[float, float, float, str]] = []

    for path in files:
        with np.load(path, allow_pickle=True) as data:
            fps = float(np.asarray(data["fps"]))
            fps_counts[fps] = fps_counts.get(fps, 0) + 1
            frames.append(int(data["joint_pos"].shape[0]))

            for key in MOTION_KEYS:
                value = data[key]
                shape_counts[key][value.shape] = shape_counts[key].get(value.shape, 0) + 1
                if not np.isfinite(value).all():
                    nonfinite.append((path.name, key))

            if "motion_joint_names" in data:
                names = [str(name) for name in data["motion_joint_names"]]
                if joint_names_ref is None:
                    joint_names_ref = names
                elif names != joint_names_ref:
                    joint_name_mismatches.append(path.name)

            if "motion_body_names" in data:
                names = [str(name) for name in data["motion_body_names"]]
                if body_names_ref is None:
                    body_names_ref = names
                elif names != body_names_ref:
                    body_name_mismatches.append(path.name)

            body_quat = data["body_quat_w"]
            quat_norm = np.linalg.norm(body_quat.reshape(-1, 4), axis=1)
            quat_norm_errors.append(float(np.max(np.abs(quat_norm - 1.0))))

            joint_pos = data["joint_pos"]
            joint_vel = data["joint_vel"]
            joint_step = float(np.max(np.abs(np.diff(joint_pos, axis=0)))) if joint_pos.shape[0] > 1 else 0.0
            joint_vel_abs = float(np.max(np.abs(joint_vel)))
            joint_step_records.append((joint_step, path.name))
            joint_vel_records.append((joint_vel_abs, path.name))

            root_z = data["body_pos_w"][:, 0, 2]
            root_z_records.append((float(root_z.min()), float(root_z.mean()), float(root_z.max()), path.name))

    print(f"files: {len(files)}")
    print(f"fps: {fps_counts}")
    print(f"frames min/mean/max: {min(frames)} / {sum(frames) / len(frames):.2f} / {max(frames)}")
    print(f"duration(s) min/mean/max: {min(frames) / 50:.2f} / {(sum(frames) / len(frames)) / 50:.2f} / {max(frames) / 50:.2f}")
    print(f"joint names: {len(joint_names_ref or [])}, mismatches: {len(joint_name_mismatches)}")
    print(f"body names: {len(body_names_ref or [])}, mismatches: {len(body_name_mismatches)}")
    print(f"nonfinite arrays: {len(nonfinite)}")
    print(f"quat max norm error: {max(quat_norm_errors):.3e}")
    print(
        "root z min/mean/max: "
        f"{min(item[0] for item in root_z_records):.3f} / "
        f"{sum(item[1] for item in root_z_records) / len(root_z_records):.3f} / "
        f"{max(item[2] for item in root_z_records):.3f}"
    )

    print("\nshape variants:")
    for key in MOTION_KEYS:
        print(f"  {key}: {len(shape_counts[key])} variants")

    print(f"\ntop {args.top_k} max per-frame joint deltas:")
    for value, name in sorted(joint_step_records, reverse=True)[: args.top_k]:
        marker = "  WARN" if value > args.max_joint_step else ""
        print(f"  {value:8.4f}  {name}{marker}")

    print(f"\ntop {args.top_k} max absolute joint velocities:")
    for value, name in sorted(joint_vel_records, reverse=True)[: args.top_k]:
        marker = "  WARN" if value > args.max_joint_vel else ""
        print(f"  {value:8.4f}  {name}{marker}")

    if nonfinite or joint_name_mismatches or body_name_mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
