"""CSV motion conversion helpers for G1 tracking datasets.

This module converts the G1 CSV motion clips used in the sports dataset into
the ``.npz`` structure expected by :class:`agile.common.motion_data.MotionData`.
The conversion is designed to run lazily at training time:

1. Parse a CSV clip containing root pose and joint positions.
2. Reconstruct full-body link poses with forward kinematics from a local MJCF.
3. Differentiate poses to obtain joint/body velocities.
4. Cache the converted clip as ``.npz`` so later runs can reuse it directly.

The implementation intentionally avoids external kinematics libraries because
the current workspace shell does not provide MuJoCo / Pinocchio / SciPy.
Instead, it parses the local G1 MJCF with :mod:`xml.etree.ElementTree` and
evaluates the simple 1-DoF joint tree directly with NumPy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


_CONVERTER_VERSION = 1
_IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
_AXIS_TO_VECTOR = {
    "x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
}


@dataclass(frozen=True)
class MotionCsvConfig:
    """Configuration for lazy CSV-to-NPZ conversion."""

    fps: float = 50.0
    position_scale: float = 0.01
    angles_in_degrees: bool = True
    rotation_order: str = "xyz"
    cache_dir: str | None = "/tmp/agile_motion_csv_cache"
    mjcf_path: str | None = None


@dataclass(frozen=True)
class _BodyNode:
    """Minimal kinematic node parsed from the MJCF body tree."""

    name: str
    parent_index: int | None
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    joint_name: str | None = None
    joint_axis: tuple[float, float, float] | None = None


def resolve_default_g1_mjcf_path() -> str:
    """Resolve the repo-local G1 MJCF used for CSV forward kinematics."""

    env_override = os.environ.get("AGILE_G1_MOTION_MJCF_PATH")
    if env_override:
        candidate = Path(env_override).expanduser()
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(f"Configured AGILE_G1_MOTION_MJCF_PATH does not exist: {candidate}")

    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / "Steadytray" / "deploy" / "deploy_mujoco" / "g1_xml" / "g1_29dof.xml"
    if candidate.is_file():
        return str(candidate)

    raise FileNotFoundError(
        "Unable to locate the G1 MJCF required for CSV motion conversion. "
        "Set MotionCsvConfig.mjcf_path or AGILE_G1_MOTION_MJCF_PATH."
    )


def ensure_motion_npz_path(motion_file: str, csv_config: MotionCsvConfig | None = None) -> str:
    """Return a loadable ``.npz`` path for either an NPZ clip or a raw CSV clip."""

    motion_path = Path(motion_file).expanduser()
    suffix = motion_path.suffix.lower()
    if suffix == ".npz":
        return str(motion_path)
    if suffix != ".csv":
        raise ValueError(f"Unsupported motion file extension: {motion_path}")

    config = csv_config or MotionCsvConfig()
    if config.cache_dir is None:
        raise ValueError("CSV motion conversion requires MotionCsvConfig.cache_dir to be set.")

    cache_dir = Path(config.cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)

    resolved_mjcf_path = Path(config.mjcf_path or resolve_default_g1_mjcf_path()).expanduser()
    if not resolved_mjcf_path.is_file():
        raise FileNotFoundError(f"CSV motion MJCF does not exist: {resolved_mjcf_path}")

    motion_stat = motion_path.stat()
    mjcf_stat = resolved_mjcf_path.stat()
    cache_key_payload = {
        "version": _CONVERTER_VERSION,
        "motion_path": str(motion_path.resolve()),
        "motion_mtime_ns": motion_stat.st_mtime_ns,
        "motion_size": motion_stat.st_size,
        "mjcf_path": str(resolved_mjcf_path.resolve()),
        "mjcf_mtime_ns": mjcf_stat.st_mtime_ns,
        "config": {**asdict(config), "mjcf_path": str(resolved_mjcf_path.resolve())},
    }
    cache_key = hashlib.sha1(json.dumps(cache_key_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    cache_path = cache_dir / f"{motion_path.stem}.{cache_key}.npz"
    if cache_path.is_file():
        return str(cache_path)

    motion_data = load_motion_csv(motion_path, MotionCsvConfig(**{**asdict(config), "mjcf_path": str(resolved_mjcf_path)}))
    np.savez(cache_path, **motion_data)
    return str(cache_path)


def convert_motion_csv_to_npz(
    csv_file: str | Path,
    output_file: str | Path,
    csv_config: MotionCsvConfig | None = None,
) -> str:
    """Convert a single CSV clip into an explicit ``.npz`` file."""

    csv_path = Path(csv_file).expanduser()
    output_path = Path(output_file).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    motion_data = load_motion_csv(csv_path, csv_config or MotionCsvConfig())
    np.savez(output_path, **motion_data)
    return str(output_path)


def load_motion_csv(csv_file: str | Path, csv_config: MotionCsvConfig) -> dict[str, np.ndarray]:
    """Load a CSV clip and return the in-memory NPZ payload expected by tracking."""

    csv_path = Path(csv_file).expanduser()
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV motion file does not exist: {csv_path}")

    mjcf_path = Path(csv_config.mjcf_path or resolve_default_g1_mjcf_path()).expanduser()
    nodes, body_names, joint_names = _parse_mjcf_tree(str(mjcf_path))

    header, values = _read_csv_table(csv_path)
    column_index = {name: idx for idx, name in enumerate(header)}

    required_root_columns = [
        "root_translateX",
        "root_translateY",
        "root_translateZ",
        "root_rotateX",
        "root_rotateY",
        "root_rotateZ",
    ]
    missing_root_columns = [name for name in required_root_columns if name not in column_index]
    if missing_root_columns:
        raise ValueError(f"CSV motion file is missing root columns: {missing_root_columns}")

    joint_pos = np.stack(
        [values[:, column_index[f"{joint_name}_dof"]] for joint_name in joint_names],
        axis=1,
    ).astype(np.float64)

    root_pos = np.stack(
        [values[:, column_index["root_translateX"]], values[:, column_index["root_translateY"]], values[:, column_index["root_translateZ"]]],
        axis=1,
    ).astype(np.float64)
    root_pos *= csv_config.position_scale

    root_euler = np.stack(
        [values[:, column_index["root_rotateX"]], values[:, column_index["root_rotateY"]], values[:, column_index["root_rotateZ"]]],
        axis=1,
    ).astype(np.float64)

    if csv_config.angles_in_degrees:
        joint_pos = np.deg2rad(joint_pos)
        root_euler = np.deg2rad(root_euler)

    root_quat = _quat_normalize(_euler_to_quat(root_euler, csv_config.rotation_order))
    body_pos_w, body_quat_w = _forward_kinematics(nodes, joint_names, joint_pos, root_pos, root_quat)

    dt = 1.0 / float(csv_config.fps)
    joint_vel = _finite_difference(joint_pos, dt)
    body_lin_vel_w = _finite_difference(body_pos_w, dt)
    body_ang_vel_w = _quaternion_angular_velocity(body_quat_w, dt)

    return {
        "fps": np.array(float(csv_config.fps), dtype=np.float32),
        "joint_pos": joint_pos.astype(np.float32),
        "joint_vel": joint_vel.astype(np.float32),
        "body_pos_w": body_pos_w.astype(np.float32),
        "body_quat_w": body_quat_w.astype(np.float32),
        "body_lin_vel_w": body_lin_vel_w.astype(np.float32),
        "body_ang_vel_w": body_ang_vel_w.astype(np.float32),
        "motion_joint_names": np.array(joint_names),
        "motion_body_names": np.array(body_names),
    }


def _read_csv_table(csv_path: Path) -> tuple[list[str], np.ndarray]:
    with csv_path.open("r", encoding="utf-8") as f:
        header = [item.strip() for item in f.readline().strip().split(",")]
    values = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.shape[1] != len(header):
        raise ValueError(f"CSV column count mismatch for {csv_path}: header={len(header)} data={values.shape[1]}")
    return header, values


@lru_cache(maxsize=8)
def _parse_mjcf_tree(mjcf_path: str) -> tuple[list[_BodyNode], list[str], list[str]]:
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"MJCF is missing <worldbody>: {mjcf_path}")

    root_body = worldbody.find("body")
    if root_body is None:
        raise ValueError(f"MJCF worldbody has no root <body>: {mjcf_path}")

    nodes: list[_BodyNode] = []
    joint_names: list[str] = []

    def recurse(body_elem: ET.Element, parent_index: int | None) -> None:
        body_name = body_elem.attrib.get("name")
        if not body_name:
            raise ValueError(f"Encountered body without a name in {mjcf_path}")

        joint_elem = None
        non_free_joints = []
        for child in body_elem.findall("joint"):
            if child.attrib.get("type", "hinge") == "free":
                continue
            non_free_joints.append(child)
        if len(non_free_joints) > 1:
            raise NotImplementedError(
                f"Body '{body_name}' in {mjcf_path} has multiple non-free joints; this converter supports one."
            )
        if non_free_joints:
            joint_elem = non_free_joints[0]

        node = _BodyNode(
            name=body_name,
            parent_index=parent_index,
            pos=tuple(_parse_float_vector(body_elem.attrib.get("pos"), 3, default=(0.0, 0.0, 0.0))),
            quat=tuple(_parse_float_vector(body_elem.attrib.get("quat"), 4, default=_IDENTITY_QUAT)),
            joint_name=joint_elem.attrib["name"] if joint_elem is not None else None,
            joint_axis=(
                tuple(_parse_float_vector(joint_elem.attrib.get("axis"), 3, default=(0.0, 0.0, 1.0)))
                if joint_elem is not None
                else None
            ),
        )
        node_index = len(nodes)
        nodes.append(node)
        if node.joint_name is not None:
            joint_names.append(node.joint_name)
        for child_body in body_elem.findall("body"):
            recurse(child_body, node_index)

    recurse(root_body, None)
    return nodes, [node.name for node in nodes], joint_names


def _forward_kinematics(
    nodes: list[_BodyNode],
    joint_names: list[str],
    joint_pos: np.ndarray,
    root_pos: np.ndarray,
    root_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    num_frames = joint_pos.shape[0]
    num_bodies = len(nodes)
    body_pos_w = np.zeros((num_frames, num_bodies, 3), dtype=np.float64)
    body_quat_w = np.zeros((num_frames, num_bodies, 4), dtype=np.float64)
    joint_index_by_name = {name: idx for idx, name in enumerate(joint_names)}

    root_node = nodes[0]
    body_pos_w[:, 0] = root_pos
    root_static_quat = np.broadcast_to(np.asarray(root_node.quat, dtype=np.float64), (num_frames, 4))
    body_quat_w[:, 0] = _quat_normalize(_quat_mul(root_quat, root_static_quat))

    for body_index, node in enumerate(nodes[1:], start=1):
        assert node.parent_index is not None
        parent_pos = body_pos_w[:, node.parent_index]
        parent_quat = body_quat_w[:, node.parent_index]

        local_pos = np.broadcast_to(np.asarray(node.pos, dtype=np.float64), (num_frames, 3))
        static_quat = np.broadcast_to(np.asarray(node.quat, dtype=np.float64), (num_frames, 4))
        if node.joint_name is not None:
            angles = joint_pos[:, joint_index_by_name[node.joint_name]]
            joint_quat = _axis_angle_to_quat(np.asarray(node.joint_axis, dtype=np.float64), angles)
            local_quat = _quat_mul(static_quat, joint_quat)
        else:
            local_quat = static_quat

        body_pos_w[:, body_index] = parent_pos + _quat_apply(parent_quat, local_pos)
        body_quat_w[:, body_index] = _quat_normalize(_quat_mul(parent_quat, local_quat))

    return body_pos_w, body_quat_w


def _parse_float_vector(value: str | None, dim: int, default: tuple[float, ...] | np.ndarray) -> np.ndarray:
    if value is None:
        return np.asarray(default, dtype=np.float64)
    parsed = np.fromstring(value, sep=" ", dtype=np.float64)
    if parsed.size != dim:
        raise ValueError(f"Expected vector of size {dim}, got {parsed.size}: {value}")
    return parsed


def _finite_difference(values: np.ndarray, dt: float) -> np.ndarray:
    if values.shape[0] <= 1:
        return np.zeros_like(values)
    if values.shape[0] == 2:
        velocity = (values[1] - values[0]) / dt
        return np.stack([velocity, velocity], axis=0)
    return np.gradient(values, dt, axis=0, edge_order=2)


def _quaternion_angular_velocity(quats: np.ndarray, dt: float) -> np.ndarray:
    if quats.shape[0] <= 1:
        return np.zeros(quats.shape[:-1] + (3,), dtype=np.float64)

    interval_delta = _quat_mul(quats[1:], _quat_conjugate(quats[:-1]))
    interval_delta = _quat_normalize(interval_delta)
    interval_delta = np.where(interval_delta[..., :1] < 0.0, -interval_delta, interval_delta)
    interval_ang_vel = _quat_to_rotvec(interval_delta) / dt

    ang_vel = np.zeros(quats.shape[:-1] + (3,), dtype=np.float64)
    ang_vel[0] = interval_ang_vel[0]
    ang_vel[-1] = interval_ang_vel[-1]
    if quats.shape[0] > 2:
        ang_vel[1:-1] = 0.5 * (interval_ang_vel[:-1] + interval_ang_vel[1:])
    return ang_vel


def _euler_to_quat(euler_xyz: np.ndarray, order: str) -> np.ndarray:
    order = order.lower()
    if set(order) != {"x", "y", "z"} or len(order) != 3:
        raise ValueError(f"Unsupported Euler rotation order: {order}")

    quats = np.broadcast_to(_IDENTITY_QUAT, (euler_xyz.shape[0], 4)).copy()
    component_index = {"x": 0, "y": 1, "z": 2}
    for axis_name in order:
        angles = euler_xyz[:, component_index[axis_name]]
        axis_quat = _axis_angle_to_quat(_AXIS_TO_VECTOR[axis_name], angles)
        quats = _quat_mul(quats, axis_quat)
    return _quat_normalize(quats)


def _axis_angle_to_quat(axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    half_angles = 0.5 * angles
    sin_half = np.sin(half_angles)[..., None]
    cos_half = np.cos(half_angles)[..., None]
    return np.concatenate([cos_half, sin_half * axis], axis=-1)


def _quat_conjugate(quats: np.ndarray) -> np.ndarray:
    result = quats.copy()
    result[..., 1:] *= -1.0
    return result


def _quat_normalize(quats: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(quats, axis=-1, keepdims=True)
    return quats / np.clip(norms, 1e-12, None)


def _quat_mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = np.moveaxis(left, -1, 0)
    rw, rx, ry, rz = np.moveaxis(right, -1, 0)
    return np.stack(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        axis=-1,
    )


def _quat_apply(quats: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    quat_vec = quats[..., 1:]
    quat_w = quats[..., :1]
    uv = np.cross(quat_vec, vectors)
    uuv = np.cross(quat_vec, uv)
    return vectors + 2.0 * (quat_w * uv + uuv)


def _quat_to_rotvec(quats: np.ndarray) -> np.ndarray:
    quats = _quat_normalize(quats)
    quats = np.where(quats[..., :1] < 0.0, -quats, quats)
    xyz = quats[..., 1:]
    xyz_norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(xyz_norm, np.clip(quats[..., :1], -1.0, 1.0))

    axis = np.zeros_like(xyz)
    nonzero = xyz_norm[..., 0] > 1e-12
    axis[nonzero] = xyz[nonzero] / xyz_norm[nonzero]
    rotvec = axis * angle
    small = ~nonzero
    rotvec[small] = 2.0 * xyz[small]
    return rotvec
