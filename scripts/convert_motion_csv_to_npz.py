#!/usr/bin/env python3
"""Convert G1 CSV motion clips into tracking-compatible NPZ files."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agile.common.motion_csv import MotionCsvConfig, convert_motion_csv_to_npz


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="CSV file or directory containing CSV files")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for converted NPZ files. Defaults to the input file's parent or the input directory itself.",
    )
    parser.add_argument("--fps", type=float, default=50.0, help="FPS value written into the output NPZ")
    parser.add_argument(
        "--position-scale",
        type=float,
        default=0.01,
        help="Scale applied to root_translateXYZ before conversion",
    )
    parser.add_argument(
        "--angles-in-radians",
        action="store_true",
        help="Treat root/joint angles in the CSV as radians instead of degrees",
    )
    parser.add_argument(
        "--rotation-order",
        type=str,
        default="xyz",
        help="Euler order used for root_rotateX/Y/Z",
    )
    parser.add_argument(
        "--mjcf-path",
        type=str,
        default=None,
        help="Optional MJCF used for forward kinematics",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing NPZ files instead of skipping them",
    )
    return parser


def main() -> None:
    parser = _build_argparser()
    args = parser.parse_args()

    input_path = Path(args.input).expanduser()
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_dir():
        csv_files = sorted(path for path in input_path.glob("*.csv") if path.name != "class_mapping.csv")
        output_dir = Path(args.output_dir).expanduser() if args.output_dir is not None else input_path
    else:
        if input_path.suffix.lower() != ".csv":
            raise ValueError(f"Input file must be a CSV clip: {input_path}")
        csv_files = [input_path]
        output_dir = (
            Path(args.output_dir).expanduser() if args.output_dir is not None else input_path.parent
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_config = MotionCsvConfig(
        fps=args.fps,
        position_scale=args.position_scale,
        angles_in_degrees=not args.angles_in_radians,
        rotation_order=args.rotation_order,
        cache_dir=None,
        mjcf_path=args.mjcf_path,
    )

    for csv_file in csv_files:
        output_file = output_dir / f"{csv_file.stem}.npz"
        if output_file.exists() and not args.overwrite:
            print(f"Skipping existing {output_file}")
            continue
        convert_motion_csv_to_npz(csv_file, output_file, csv_config=csv_config)
        print(f"Converted {csv_file} -> {output_file}")


if __name__ == "__main__":
    main()
