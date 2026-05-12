# SPDX-License-Identifier: Apache-2.0

"""Run a tracking checkpoint and report simple balance diagnostics."""

# flake8: noqa

import argparse
import json

from isaaclab.app import AppLauncher

import cli_args  # isort: skip


parser = argparse.ArgumentParser(description="Check a tracking policy checkpoint on a chosen motion clip.")
parser.add_argument("--task", type=str, default="Tracking-Flat-G1-v0", help="Gym task ID.")
parser.add_argument("--motion_file", type=str, required=True, help="Single .npz/.csv motion clip to evaluate.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments.")
parser.add_argument("--num_steps", type=int, required=True, help="Number of policy steps to run.")
parser.add_argument("--result_path", type=str, default="", help="Optional JSON file to write the diagnostics.")
parser.add_argument(
    "--disable_interval_events",
    action="store_true",
    default=True,
    help="Disable interval random pushes/forces for cleaner evaluation.",
)

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import agile.isaaclab_extras.monkey_patches
import agile.rl_env.tasks  # noqa: F401
from agile.rl_env.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_tasks.utils import parse_env_cfg
from rsl_rl.runners import OnPolicyRunner


def _disable_interval_events(env_cfg) -> None:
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
        use_fabric=True,
    )
    if hasattr(env_cfg, "eval"):
        env_cfg.eval()

    env_cfg.commands.motion.motion_file = args_cli.motion_file
    env_cfg.commands.motion.motion_dir = ""
    env_cfg.commands.motion.motion_files = []
    _disable_interval_events(env_cfg)

    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    checkpoint_path = retrieve_file_path(args_cli.checkpoint)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    print(f"[INFO] Loading checkpoint: {checkpoint_path}")
    runner.load(checkpoint_path, load_optimizer=False)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    obs, _ = env.get_observations()
    robot = env.unwrapped.scene["robot"]

    done_count = 0
    first_done_step = None
    min_root_z = float("inf")
    max_root_z = float("-inf")
    final_root_z = float("nan")

    with torch.inference_mode():
        for step in range(args_cli.num_steps):
            root_z = robot.data.root_pos_w[:, 2]
            min_root_z = min(min_root_z, float(root_z.min().item()))
            max_root_z = max(max_root_z, float(root_z.max().item()))
            final_root_z = float(root_z[0].item())

            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if torch.any(dones):
                count = int(dones.sum().item())
                done_count += count
                if first_done_step is None:
                    first_done_step = step

    root_z = robot.data.root_pos_w[:, 2]
    min_root_z = min(min_root_z, float(root_z.min().item()))
    max_root_z = max(max_root_z, float(root_z.max().item()))
    final_root_z = float(root_z[0].item())

    result = {
        "steps": args_cli.num_steps,
        "done_count": done_count,
        "first_done_step": first_done_step,
        "min_root_z": min_root_z,
        "max_root_z": max_root_z,
        "final_root_z": final_root_z,
    }
    print("[RESULT]", json.dumps(result, indent=2), flush=True)
    if args_cli.result_path:
        with open(args_cli.result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
