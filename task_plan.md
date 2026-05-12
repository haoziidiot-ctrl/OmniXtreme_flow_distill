# Task Plan

## Goal
梳理 AGILE 项目中 `agile/rl_env/tasks/tracking` 的 teacher 训练接口，并给出后续实现 OmniXtreme 风格 flow matching distillation 的可落地方案。

## Phases
| Phase | Status | Notes |
| --- | --- | --- |
| 1. 读取 tracking task 配置与注册入口 | complete | `Tracking-Flat-G1-v0`，G1 29DoF，policy obs 约 154 dim，action 29 dim |
| 2. 追踪训练 runner 与 policy checkpoint 接口 | complete | RSL checkpoint 可经 `OnPolicyRunner.get_inference_policy` 或导出 JIT 加载；现有 distillation 只支持单 teacher |
| 3. 设计 flow matching distillation 模块边界 | complete | 建议独立 `flow_matching` 模块，包含 teacher bank、flow policy、buffer、trainer |
| 4. 输出实施顺序与需要新增文件 | complete | 给出优先级、坑点、可复用代码 |

## Questions
- teacher checkpoint 的命名与 motion id 映射是否已有约定？
- flow student 是否要先做 teacher-rollout offline bootstrap，还是直接 DAgger？
- distillation 是否先只做 IsaacLab sim 内训练，后续再接 residual post-training？

## Errors Encountered
| Error | Attempt | Resolution |
| --- | --- | --- |
| `ls rl_env/tasks/tracking` path missing | 1 | 实际代码路径是 `agile/rl_env/tasks/tracking` |
