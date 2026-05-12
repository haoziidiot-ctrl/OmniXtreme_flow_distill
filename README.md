# OmniXtreme 双阶段运动跟踪训练框架

[OmniXtreme](https://extreme-humanoid.github.io/) 是一个双阶段运动跟踪训练框架，旨在突破人形机器人高动态控制中的“通用性障碍”。本项目基于 Nvidia 的 [AGILE](https://github.com/nvidia-isaac/WBC-AGILE) 框架，并使用 [BONESSEED 数据集](https://huggingface.co/datasets/bones-studio/seed) 中 G1-29DOF 的数据进行训练。

## 框架概览

- Stage 1：专家策略训练，将动作分为多个类别，对每个类别训练单独的 Tracking 策略，形成多个专家策略，为 Stage 2 蒸馏提供教师模型。本项目演示了三个动作类型的专家策略训练，数据存放于 `motion/` 文件夹下。
- Stage 2：流匹配蒸馏训练，利用 Stage 1 的专家策略，通过流匹配蒸馏到一个通用策略，可生成通用策略来跟踪不同类别动作。原项目只提供少数动作，第二阶段开源代码未提供，本项目演示 dancing 类动作的 9 个小分类动作。

## 数据集

- 数据来源：BONESSEED ([链接](https://huggingface.co/datasets/bones-studio/seed))  
- 动作数据已重定向至 G1-29DOF。  
- 小分类数据集已格式化为训练 Tracking 策略所需格式，存放在 `motion/` 文件夹。  
- 若需其他数据，可在官方页面自行下载。

## 环境搭建
根据[AGILE](https://github.com/nvidia-isaac/WBC-AGILE)要求配置conda环境即可

## 训练命令

```bash
# Stage 1：Tracking 策略训练
conda activate agile_env
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
python scripts/train.py \
  --task Tracking-Flat-G1-v0 \
  --num_envs 4096 \
  --headless \
  --logger wandb \
  --log_project_name running_dancing \
  --run_name running_dancing \
env.commands.motion.motion_dir=motion/g1_dance_npz_by_type/running_dancing
```

```bash
# Stage 2：流匹配蒸馏训练
conda activate agile_env
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy TERM=xterm \
python scripts/train.py \
  --task Tracking-Flat-G1-Flow-Distillation-v0 \
  --num_envs 4096 \
  --headless \
  --logger wandb \
  --log_project_name g1_flow_distill \
  --run_name g1_flow_distill \
env.motion_manifest_path=model/g1_tracking/teacher_manifest.json \
agent.algorithm.teacher_bank_cfg.manifest_path=model/g1_tracking/teacher_manifest.json \
agent.algorithm.teacher_bank_cfg.allow_missing_teachers=false
```

### 可视化专家策略

```bash
conda activate agile_env
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy TERM=xterm \
python scripts/record_tracking_policy.py \
  --task Tracking-Flat-G1-v0 \
  --num_envs 1 \
  --headless \
  --video \
  --video_length <motion_length> \
  --num_steps <motion_length> \
  --video_dir logs/videos/<motion_name> \
  --checkpoint model/g1_tracking/running_dancing.pt \
  --motion_file motion/g1_dance_npz_by_type_10/running_dancing/dance_hiphop_2_step_180_R_fast_001__A316_M.npz
```

## Sim2Sim 
### Stage 1

```bash
conda activate agile_env 
python scripts/sim2mujoco_eval.py \
  --checkpoint model/g1_tracking/jit/running_dancing.pt \
  --config model/g1_tracking/yaml/running_dancing_sim2mujoco.yaml \
  --mjcf g1_description/scene_29dof.xml
```

### Stage 2
```bash
conda activate agile_env
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy TERM=xterm \
python scripts/sim2mujoco_eval.py \
  --checkpoint model/g1_folw_distill/jit/g1_flow_distill_13200_cuda.pt \
  --config model/g1_folw_distill/yaml/tracking_flat_g1_flow_distillation_v0_IO_descriptors.yaml \
  --mjcf g1_description/scene_29dof.xml
```

#### 提示：具体 motion 可在对应 YAML 文件中替换 motion_dir 参数