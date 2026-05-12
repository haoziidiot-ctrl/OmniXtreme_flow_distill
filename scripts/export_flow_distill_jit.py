# SPDX-License-Identifier: Apache-2.0

"""Export a flow-distillation checkpoint to a TorchScript policy."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from tensordict import TensorDict

from agile.algorithms.rsl_rl.rsl_rl.modules.flow_matching_transformer_policy import FlowMatchingTransformerPolicy


class FlowJitWrapper(torch.nn.Module):
    """Minimal TorchScript wrapper around the flow actor's flat-observation path."""

    def __init__(self, actor: torch.nn.Module):
        super().__init__()
        self.actor = copy.deepcopy(actor)
        self.normalizer = torch.nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor._forward_flat(self.normalizer(x))

    @torch.jit.export
    def reset(self):
        pass


def _build_policy() -> FlowMatchingTransformerPolicy:
    obs_template = TensorDict(
        {
            "command": torch.zeros(15, 58),
            "motion_anchor_ori_b": torch.zeros(15, 6),
            "base_ang_vel": torch.zeros(15, 3),
            "joint_pos": torch.zeros(15, 29),
            "joint_vel": torch.zeros(15, 29),
            "actions": torch.zeros(15, 29),
        },
        batch_size=[],
    )
    return FlowMatchingTransformerPolicy(
        obs_template,
        None,
        29,
        token_mlp_hidden_dims=[256, 256],
        token_dim=256,
        transformer_num_layers=4,
        transformer_num_heads=8,
        transformer_ff_dim=1024,
        transformer_dropout=0.0,
        history_length=15,
        state_embedding_dim=1024,
        time_embedding_dim=1024,
        flow_head_hidden_dims=[2048, 2048, 2048],
        action_sampling_steps=5,
        init_noise_std=0.1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Flow-distillation model_*.pt checkpoint.")
    parser.add_argument("--output", type=Path, required=True, help="Output TorchScript .pt path.")
    parser.add_argument("--device", type=str, default="cpu", help="Device used for tracing, e.g. cpu or cuda.")
    args = parser.parse_args()

    device = torch.device(args.device)
    policy = _build_policy()
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()

    wrapper = FlowJitWrapper(policy.actor).eval().to(device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    example_input = torch.zeros(2310, device=device)
    torch.jit.trace(wrapper, example_input, check_trace=False).save(str(args.output))

    model = torch.jit.load(str(args.output), map_location=device).eval()
    with torch.no_grad():
        output = model(torch.zeros(2310, device=device))
    print(f"[INFO] Exported TorchScript policy: {args.output}")
    print(f"[INFO] Smoke output shape: {tuple(output.shape)}, finite={bool(torch.isfinite(output).all())}")


if __name__ == "__main__":
    main()
