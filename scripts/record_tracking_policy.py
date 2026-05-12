# SPDX-License-Identifier: Apache-2.0

"""Record a tracking policy checkpoint on a chosen motion clip."""

# flake8: noqa

import argparse
import os
import time

from isaaclab.app import AppLauncher

import cli_args  # isort: skip


parser = argparse.ArgumentParser(description="Record a trained tracking policy in Isaac Lab.")
parser.add_argument("--task", type=str, default="Tracking-Flat-G1-v0", help="Gym task ID.")
parser.add_argument("--motion_file", type=str, default="", help="Single .npz/.csv motion clip to visualize.")
parser.add_argument("--motion_dir", type=str, default="", help="Directory of motions to sample from.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to render.")
parser.add_argument("--num_steps", type=int, default=500, help="Number of policy steps to run.")
parser.add_argument("--video", action="store_true", default=False, help="Record a video.")
parser.add_argument("--video_length", type=int, default=500, help="Recorded video length in policy steps.")
parser.add_argument("--video_dir", type=str, default="logs/videos/tracking_policy", help="Video output directory.")
parser.add_argument("--export_jit", type=str, default="", help="Optional path to export a TorchScript policy.")
parser.add_argument("--real-time", action="store_true", default=False, help="Throttle playback to real time.")
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable Fabric and use USD I/O operations.",
)
parser.add_argument(
    "--disable_interval_events",
    action="store_true",
    default=True,
    help="Disable interval random pushes/forces for cleaner visualization.",
)

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import agile.isaaclab_extras.monkey_patches
import agile.rl_env.tasks  # noqa: F401
from agile.rl_env.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab_tasks.utils import parse_env_cfg
from rsl_rl.runners import OnPolicyRunner


def _set_motion_source(env_cfg) -> None:
    """Point the tracking command at one motion source."""
    if not hasattr(env_cfg.commands, "motion"):
        raise AttributeError("This script expects env_cfg.commands.motion to exist.")

    if args_cli.motion_file and args_cli.motion_dir:
        raise ValueError("Set only one of --motion_file or --motion_dir.")

    if args_cli.motion_file:
        env_cfg.commands.motion.motion_file = args_cli.motion_file
        env_cfg.commands.motion.motion_dir = ""
        env_cfg.commands.motion.motion_files = []
    elif args_cli.motion_dir:
        env_cfg.commands.motion.motion_file = ""
        env_cfg.commands.motion.motion_dir = args_cli.motion_dir
        env_cfg.commands.motion.motion_files = []


def _disable_interval_events(env_cfg) -> None:
    """Remove interval-mode disturbances while keeping reset/startup behavior."""
    if not args_cli.disable_interval_events or not hasattr(env_cfg, "events") or env_cfg.events is None:
        return

    removed = []
    for name in list(vars(env_cfg.events).keys()):
        event = getattr(env_cfg.events, name, None)
        if getattr(event, "mode", None) == "interval":
            delattr(env_cfg.events, name)
            removed.append(name)
    if removed:
        print(f"[INFO] Disabled interval events: {removed}")


def main() -> None:
    if not args_cli.checkpoint:
        raise ValueError("Please provide --checkpoint with a model_*.pt path.")

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    if hasattr(env_cfg, "eval"):
        env_cfg.eval()

    _set_motion_source(env_cfg)
    _disable_interval_events(env_cfg)

    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    checkpoint_path = retrieve_file_path(args_cli.checkpoint)

    render_mode = "rgb_array" if args_cli.video else None
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=render_mode)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.abspath(args_cli.video_dir),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording video.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    print(f"[INFO] Loading checkpoint: {checkpoint_path}")
    runner.load(checkpoint_path, load_optimizer=False)

    if args_cli.export_jit:
        export_dir = os.path.dirname(os.path.abspath(args_cli.export_jit))
        export_name = os.path.basename(args_cli.export_jit)
        export_policy_as_jit(runner.alg.policy, runner.obs_normalizer, path=export_dir, filename=export_name)
        print(f"[INFO] Exported TorchScript policy: {args_cli.export_jit}")

    policy = runner.get_inference_policy(device=env.unwrapped.device)

    dt = env.unwrapped.step_dt
    obs, _ = env.get_observations()

    steps = min(args_cli.num_steps, args_cli.video_length if args_cli.video else args_cli.num_steps)
    print(f"[INFO] Running {steps} steps with {env.num_envs} env(s).")
    with torch.inference_mode():
        for _ in range(steps):
            start = time.time()
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
            if args_cli.real_time:
                sleep_time = dt - (time.time() - start)
                if sleep_time > 0:
                    time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
