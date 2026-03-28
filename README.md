# GRPO Model Alignment

基于 GRPO (Group Relative Policy Optimization) 算法的大模型对齐项目。

## 项目简介

本项目实现了从 SFT 到 GRPO 的完整对齐流水线，用于提升大模型的指令跟随能力和逻辑推理能力。

### 核心特性

- **冷启动 SFT**: 使用高质量思维链数据进行监督微调
- **GRPO 强化学习**: 复现 DeepSeek-R1 的核心对齐算法
- **多维奖励系统**: 准确性、格式、长度惩罚等多维度奖励
- **推理加速**: 支持 vLLM 加速推理

## 项目结构

```
.
├── config.py          # 配置管理
├── dataset.py         # 数据集处理
├── reward.py          # 奖励函数
├── sft_trainer.py     # SFT 训练器
├── grpo_trainer.py   # GRPO 训练器
├── train.py           # 主训练脚本
├── evaluate.py        # 评估脚本
├── inference.py       # 推理脚本
├── utils.py          # 工具函数
├── requirements.txt   # 依赖
└── data/             # 数据目录
    ├── sft_sample.json
    └── grpo_sample.json
```

## 安装

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 训练 SFT 模型

```bash
python train.py \
    --stage sft \
    --model_name Qwen/Qwen3-1.7B-Base \
    --sft_data ./data/sft_sample.json \
    --output_dir ./output/sft
```

### 2. 训练 GRPO 模型

```bash
python train.py \
    --stage grpo \
    --model_path ./output/sft/final \
    --grpo_data ./data/grpo_sample.json \
    --output_dir ./output/grpo
```

### 3. 一站式训练

```bash
python train.py \
    --stage both \
    --model_name Qwen/Qwen3-1.7B-Base \
    --sft_data ./data/sft_sample.json \
    --grpo_data ./data/grpo_sample.json \
    --output_dir ./output
```

### 4. 评估模型

```bash
python evaluate.py \
    --model_path ./output/grpo/final \
    --data_path ./data/grpo_sample.json \
    --output eval_results.json
```

### 5. 推理

```bash
# 交互模式
python inference.py \
    --model_path ./output/grpo/final \
    --mode interactive

# 批量推理
python inference.py \
    --model_path ./output/grpo/final \
    --mode batch \
    --input ./data/grpo_sample.json \
    --output inference_results.json
```

## 数据格式

### SFT 数据格式

```json
{
    "prompt": "问题内容",
    "thinking": "推理过程",
    "answer": "最终答案",
    "system": "系统提示（可选）"
}
```

### GRPO 数据格式

```json
{
    "prompt": "问题内容",
    "reference": "参考答案",
    "answer": "答案（可选）"
}
```

## 配置说明

主要配置参数：

- `model.model_name`: 模型名称
- `model.use_lora`: 是否使用 LoRA
- `grpo.num_generations`: 每 prompt 生成的 response 数量
- `grpo.grpo_beta`: KL 散度系数
- `grpo.grpo_eps`: clip 范围

详细配置请参考 `config.py`。

## 奖励函数

项目实现了多维度奖励系统：

1. **准确性奖励**: 验证答案正确性
2. **格式奖励**: 检查输出格式（think/answer 标签）
3. **长度惩罚**: 惩罚过长响应
4. **步骤奖励**: 鼓励多步推理

## GRPO 算法

GRPO 的核心思想：

1. 对每个 prompt 采样多个 response
2. 使用组内奖励均值计算优势函数: $A_i = \frac{r_i - \mu_G}{\sigma_G}$
3. 使用 PPO-style clip 目标更新策略
4. 摒弃 Critic 网络，降低显存开销

## 注意事项

- 需要 GPU 运行环境
- 建议使用 bfloat16 精度训练
- 可以通过 LoRA 降低显存占用

## 参考

- [DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1)
- [GRPO](https://arxiv.org/abs/2402.14778)
- [PPO](https://arxiv.org/abs/1707.06347)
