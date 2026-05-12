# Findings

## Scope
- 当前任务是分析已有 tracking teacher 训练代码，设计后续 flow matching distillation。
- 目标不是修改 teacher 训练本身，而是在其 checkpoint 和环境接口之上增加 specialist-to-unified 蒸馏流程。

## Initial Path Notes
- 用户提到的 `agile/rl_env/tasks/tracking` 存在于包目录下。
- 顶层裸路径 `rl_env/tasks/tracking` 不存在。

## Tracking Teacher Interface
- `Tracking-Flat-G1-v0` 注册在 `agile/rl_env/tasks/tracking/g1/__init__.py`，环境配置为 `G1FlatEnvCfg`，runner 配置为 `G1FlatPPORunnerCfg`。
- teacher 使用 `G1_29DOF_BeyondMimic`，动作为 IsaacLab `JointPositionActionCfg(asset_name="robot", joint_names=[".*"], use_default_offset=True)`，action scale 来自 `G1_29DOF_ACTION_SCALE`。
- 控制周期与论文一致：`sim.dt=0.005`、`decimation=4`，即 20ms / 50Hz；episode length 为 10s。
- policy observation 顺序是：`generated_commands(motion)`、`motion_anchor_ori_b`、`base_ang_vel`、`joint_pos_rel`、`joint_vel_rel`、`last_action`。
- 对 G1 29DoF，policy obs 维度预计为 `58 + 6 + 3 + 29 + 29 + 29 = 154`；action 维度为 29。
- `MotionCommand.command` 是 reference `joint_pos` 与 `joint_vel` 拼接，不含 motion id；motion id 保存在 `MotionCommand.motion_ids`。
- `MotionCommand` 已支持 `motion_dir` / `motion_files` 多 motion 均匀采样，也支持 motion 文件到 robot joint/body 顺序的 remap。

## Existing Distillation
- 现有 `rsl_rl.algorithms.Distillation` 是普通 MSE behavior cloning：student rollout、单 teacher 产生 `privileged_actions`，loss 为 `mse(student_action, teacher_action)`。
- 现有 `StudentTrainedTeacher` 只加载一个 JIT teacher，不能直接处理多个 motion-specific teacher，也没有 flow matching loss。
- 因此 OmniXtreme 风格蒸馏应新增独立的 flow policy module / algorithm / runner，而不是硬改现有 MSE distillation。

## Proposed Flow Matching Distillation Design
- teacher 推荐在训练后统一导出成 JIT `policy.pt`，蒸馏阶段用 `torch.jit.load` 构建 `TeacherBank`；`scripts/eval.py` 已有 regular checkpoint 到 JIT/ONNX 的导出路径。
- `TeacherBank` 需要读取环境中 `MotionCommand.motion_ids`，按 motion id 分组 batch 查询对应 teacher，输出 `a_expert`。
- flow student 的条件可以从当前 flat policy obs 切分：`command=58`，`motion_anchor_ori_b=6`，`base_ang_vel=3`，`joint_pos=29`，`joint_vel=29`，`last_action=29`。
- 与论文最接近的条件划分：`c=[command, motion_anchor_ori_b]`，`p=[base_ang_vel, joint_pos, joint_vel, last_action]`，`h` 用 trainer 内部维护的最近 15 步 `p` 历史。
- v0 可先实现平坦条件编码器；v1 再改成论文的 tokenized Transformer：`p` token、`c` token、15 个 history token，共 17 tokens。
- 训练顺序建议先 teacher-rollout bootstrap，再 student-rollout DAgger，避免随机 flow student 一开始 rollout 数据过差。
