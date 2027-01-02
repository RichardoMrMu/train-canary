<div align="center">

# train-canary

**面向 LLM SFT / RL 训练管线的零 GPU 静默 Bug 预检与不变量哨兵。**

在烧掉 8×H100 集群小时之前，用 **<0.1 秒（纯 CPU）** 拦下那些**不会报错但会毁掉训练**的静默 Bug。

[![CI](https://github.com/RichardoMrMu/train-canary/actions/workflows/ci.yml/badge.svg)](https://github.com/RichardoMrMu/train-canary/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero-22c55e)](#安装)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

[English](README.md) | 简体中文

<br />

![train-canary demo](assets/demo.gif)

</div>

---

## 为什么做 `train-canary`？

大模型分布式后训练（`PyTorch`、`Transformers`、`TRL`、`ms-swift`、`verl`、`LlamaFactory`）里最致命的 Bug 往往**不会抛任何异常**，任务能跑完几百小时，但模型效果悄悄崩掉：

- **多卡 DDP × `loss_scale` 静默放大 8 倍**：单卡（×1）完全暴露不出来，8 卡直接把 `eval_loss` 乘 8，干扰 `load_best_model_at_end` 与 early stopping（真实案例：[modelscope/ms-swift#10921](https://github.com/modelscope/ms-swift/issues/10921)，上游修复已合入 **[modelscope/ms-swift#10924](https://github.com/modelscope/ms-swift/pull/10924)**）；
- **EOS 被当作 PAD 掩成 `-100`**：当 `pad_token_id == eos_token_id` 且 collator 写了 `labels[labels == pad_id] = -100`，模型永远学不会停下来，推理一直输出到 `max_new_tokens`；
- **Prompt 漏 Mask / 截断全 `-100` Batch**：0% mask 导致在 user prompt 上算 loss，100% mask 导致静默 `NaN` 或零梯度步；
- **梯度累积长度不均漂移**：对不同有效长度微批次直接取 mean 的平均，造成 50%+ 梯度权重漂移；
- **Packed 序列未重置 `position_ids`**：拼接多条样本后跨文档共享递增位置编码，破坏 RoPE；
- **Tool-Call 模板字段静默丢失**：预处理丢掉 `tool_call_id`、`tool.name` 或尾部 `eos_token`；
- **GRPO / RLVR 零方差退化组**：同一 prompt 组内 rollout 奖励全相等（`std == 0`），静默产生零优势零梯度步。

`train-canary` **零强制依赖、无需 GPU**，原生鸭子类型兼容 `torch.Tensor` / `np.ndarray` / Python 列表，可在 Step 0 前一键拦截。

---

## 内置检测项（`TC001` – `TC007`）

| 编号 | 检测项 | 拦截的静默失效模式 |
| :--- | :--- | :--- |
| **`TC001`** | **EOS Loss 掩码检测** | `input_ids` 缺失 EOS，或所有 EOS 在 `labels` 中被误置为 `-100`。 |
| **`TC002`** | **Label Mask 完整性** | `0%` mask（Prompt 泄露）、`100%` mask（NaN/零梯度）及单行全截断告警（`WARN`）。 |
| **`TC003`** | **DDP / `num_items_in_batch` 缩放校验** | CPU 模拟 `world_size=1` vs `8`，拦截 `num_items_in_batch=None` 原地覆写导致多卡 loss 放大。 |
| **`TC004`** | **Grad-Accum Token 等价性** | 校验不均匀微批次累积结果是否严格等于全局 token 加权均值。 |
| **`TC005`** | **Packed 序列位置重置** | 检测多样本拼接边界后 `position_ids` 缺失或未归零。 |
| **`TC006`** | **Tool-Call 模板往返校验** | 校验渲染后的训练文本是否保留 `tool.name`、`tool_call_id` 与 `eos_token`。 |
| **`TC007`** | **GRPO / RL 奖励方差检测** | 检测 `NaN`/`Inf` 奖励或高比例零方差组导致的无效 rollout 算力浪费。 |

> **真实生产拦截案例（`TC003` → 已合入上游主干）**
> `TC003` 捕获了 `num_items_in_batch = None` 原地覆写导致多卡 DDP `eval_loss` 按 `world_size` 静默放大 `8×` 的零报错缺陷。
> 该缺陷在单卡（`×1`）下完全隐形，却在多卡训练中静默破坏 `load_best_model_at_end` 最优权重选择与 early stopping 判定。
> 修复 PR 已正式合入 **[modelscope/ms-swift#10924](https://github.com/modelscope/ms-swift/pull/10924)**（Issue [#10921](https://github.com/modelscope/ms-swift/issues/10921)）。

---

## 安装与快速上手

```bash
git clone https://github.com/RichardoMrMu/train-canary.git
cd train-canary
pip install -e .

# 运行内置对比 Demo 并生成独立暗色 HTML 报告
train-canary demo --html preflight_report.html

# 检查你导出的训练 Batch JSON（存在 FAIL 时返回退出码 1，可直接卡 CI）
train-canary inspect examples/sample_buggy_batch.json
```

### 一行接入 `HF Transformers` / `TRL` / `ms-swift`

```python
from train_canary import TrainCanaryCallback

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    callbacks=[TrainCanaryCallback(tokenizer=tokenizer)],
)
trainer.train()  # 在 Step 0 开始前由 rank 0 自动预检，命中静默 Bug 立刻阻断
```

## 开源协议

[Apache-2.0](LICENSE) © 2026 [RichardoMrMu](https://github.com/RichardoMrMu)
