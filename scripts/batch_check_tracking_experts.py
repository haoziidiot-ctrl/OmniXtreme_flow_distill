# SPDX-License-Identifier: Apache-2.0

"""Batch-check tracking experts on fixed motion clips."""

# flake8: noqa

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

import cli_args  # isort: skip


parser = argparse.ArgumentParser(description="Batch-check a tracking policy on a directory of motion clips.")
parser.add_argument("--task", type=str, default="Tracking-Flat-G1-v0", help="Gym task ID.")
parser.add_argument("--motion_dir", type=str, required=True, help="Directory containing .npz motion clips.")
parser.add_argument("--max_motions", type=int, default=10, help="Number of sorted motions to evaluate.")
parser.add_argument("--fall_height", type=float, default=0.45, help="Root-z threshold used to classify a fall.")
parser.add_argument("--result_path", type=str, required=True, help="JSON file to write results.")
parser.add_argument(
    "--disable_terminations",
    action="store_true",
    default=False,
    help="Remove all environment termination terms so visualization/evaluation never resets early.",
)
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


def _disable_terminations(env_cfg) -> None:
    if not args_cli.disable_terminations or not hasattr(env_cfg, "terminations") or env_cfg.terminations is None:
        return

    removed = []
    for name in list(vars(env_cfg.terminations).keys()):
        delattr(env_cfg.terminations, name)
        removed.append(name)
    if removed:
        print(f"[INFO] Disabled termination terms: {removed}")


def _load_motion_files() -> list[str]:
    motion_dir = Path(args_cli.motion_dir)
    motion_files = sorted(motion_dir.glob("*.npz"))[: args_cli.max_motions]
    if not motion_files:
        raise FileNotFoundError(f"No .npz files found in {motion_dir}")
    return [str(path) for path in motion_files]


def _set_fixed_motion_state(env, command, motion_count: int) -> None:
    robot = env.unwrapped.scene["robot"]
    env_ids = torch.arange(motion_count, device=env.unwrapped.device)
    command.motion_ids[:] = env_ids
    command.time_steps[:] = 0

    root_pos = command.body_pos_w[:, 0].clone()
    root_ori = command.body_quat_w[:, 0].clone()
    root_lin_vel = command.body_lin_vel_w[:, 0].clone()
    root_ang_vel = command.body_ang_vel_w[:, 0].clone()
    joint_pos = command.joint_pos.clone()
    joint_vel = command.joint_vel.clone()

    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    robot.write_root_state_to_sim(torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1), env_ids=env_ids)
    env.unwrapped.sim.forward()


def main() -> None:
    if not args_cli.checkpoint:
        raise ValueError("Please provide --checkpoint with a model_*.pt path.")

    motion_files = _load_motion_files()
    num_envs = len(motion_files)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=num_envs, use_fabric=True)
    if hasattr(env_cfg, "eval"):
        env_cfg.eval()
    env_cfg.commands.motion.motion_file = ""
    env_cfg.commands.motion.motion_dir = ""
    env_cfg.commands.motion.motion_files = motion_files
    _disable_interval_events(env_cfg)
    _disable_terminations(env_cfg)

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

    command = env.unwrapped.command_manager.get_term("motion")
    _set_fixed_motion_state(env, command, num_envs)
    obs, _ = env.get_observations()
    robot = env.unwrapped.scene["robot"]

    motion_lengths = command.motion_lengths[:num_envs].detach().cpu().tolist()
    max_steps = max(int(length) for length in motion_lengths)
    done_count = torch.zeros(num_envs, dtype=torch.long, device=env.unwrapped.device)
    first_done_step = torch.full((num_envs,), -1, dtype=torch.long, device=env.unwrapped.device)
    first_fall_step = torch.full((num_envs,), -1, dtype=torch.long, device=env.unwrapped.device)
    min_root_z = torch.full((num_envs,), float("inf"), device=env.unwrapped.device)
    max_root_z = torch.full((num_envs,), float("-inf"), device=env.unwrapped.device)
    final_root_z = torch.zeros(num_envs, device=env.unwrapped.device)

    with torch.inference_mode():
        for step in range(max_steps):
            active = torch.tensor([step < int(length) for length in motion_lengths], device=env.unwrapped.device)
            root_z = robot.data.root_pos_w[:, 2]
            min_root_z[active] = torch.minimum(min_root_z[active], root_z[active])
            max_root_z[active] = torch.maximum(max_root_z[active], root_z[active])
            final_root_z[active] = root_z[active]

            newly_fallen = active & (root_z < args_cli.fall_height) & (first_fall_step < 0)
            first_fall_step[newly_fallen] = step

            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            dones = dones.bool() & active
            done_count += dones.long()
            new_done = dones & (first_done_step < 0)
            first_done_step[new_done] = step

    results = []
    for i, motion_file in enumerate(motion_files):
        results.append(
            {
                "motion_file": motion_file,
                "motion_name": Path(motion_file).name,
                "steps": int(motion_lengths[i]),
                "done_count": int(done_count[i].item()),
                "first_done_step": None if int(first_done_step[i].item()) < 0 else int(first_done_step[i].item()),
                "fell": bool(int(first_fall_step[i].item()) >= 0),
                "first_fall_step": None if int(first_fall_step[i].item()) < 0 else int(first_fall_step[i].item()),
                "min_root_z": float(min_root_z[i].item()),
                "max_root_z": float(max_root_z[i].item()),
                "final_root_z": float(final_root_z[i].item()),
            }
        )

    output = {
        "checkpoint": str(checkpoint_path),
        "motion_dir": args_cli.motion_dir,
        "fall_height": args_cli.fall_height,
        "results": results,
    }
    Path(args_cli.result_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args_cli.result_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print("[RESULT]", json.dumps(output, indent=2), flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
