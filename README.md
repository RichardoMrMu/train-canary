<div align="center">

# train-canary

**Zero-GPU silent-bug preflight & invariant guard for LLM SFT / RL training pipelines.**

Catch the bugs that **never raise an exception** — before you burn 8×H100 hours.

[![CI](https://github.com/RichardoMrMu/train-canary/actions/workflows/ci.yml/badge.svg)](https://github.com/RichardoMrMu/train-canary/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero-22c55e)](#installation)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

English | [简体中文](README_CN.md)

<br />

![train-canary demo](assets/demo.gif)

</div>

---

## Why `train-canary`?

Distributed LLM post-training (`PyTorch`, `Transformers`, `TRL`, `ms-swift`, `verl`, `LlamaFactory`) rarely crashes on math or data-pipeline bugs. Instead, jobs run cleanly for days while silently producing:

- **8× distorted multi-GPU eval loss** (invisible on 1 GPU, breaks `load_best_model_at_end` & early stopping — caught in [modelscope/ms-swift#10921](https://github.com/modelscope/ms-swift/issues/10921) and fixed upstream in **[modelscope/ms-swift#10924](https://github.com/modelscope/ms-swift/pull/10924)**);
- **Infinite generation loops** because `pad_token_id == eos_token_id` masked every EOS label to `-100`;
- **Prompt leakage or all-`-100` truncated batches** causing silent `NaN` / zero-gradient steps;
- **50%+ gradient-accumulation drift** from averaging uneven micro-batch means instead of normalizing by total active tokens;
- **Cross-document RoPE corruption** when packed sequences forget to reset `position_ids` after EOS;
- **Silent tool-calling regressions** when preprocessing drops `tool_call_id` or `tool.name`;
- **Wasted RLVR / GRPO rollout compute** when prompt groups have zero reward variance (`std == 0`).

`train-canary` runs deterministic structural & mathematical invariants in **<0.1 seconds on CPU (zero GPU, zero required dependencies)** — directly compatible with plain Python lists, NumPy arrays, and `torch.Tensor`s.

---

## Built-In Silent-Bug Checks (`TC001` – `TC007`)

| ID | Check | What It Catches Before Step 0 |
| :--- | :--- | :--- |
| **`TC001`** | **EOS Token Loss Masking** | `eos_token_id` missing from `input_ids` or masked to `-100` (e.g. `labels[labels == pad_token_id] = -100` when `pad == eos`). |
| **`TC002`** | **Label Mask Integrity** | `0%` masked tokens (prompt leakage), `100%` masked batches (`NaN`/zero-grad), or truncated all-`-100` rows (`WARN`). |
| **`TC003`** | **DDP / `num_items_in_batch` Loss Scaling** | Simulates `world_size=1` vs `world_size=8` on CPU to catch in-place `num_items_in_batch=None` mutation that scales eval loss by `world_size`. |
| **`TC004`** | **Grad-Accum Token Equivalence** | Compares your accumulation reduction against exact token-weighted full-batch mean across uneven micro-batch lengths. |
| **`TC005`** | **Packed Sequence Position Reset** | Detects packed multi-sample rows (`... EOS next_doc ...`) where `position_ids` is `None` or fails to reset to `0`. |
| **`TC006`** | **Tool-Call Template Roundtrip** | Verifies rendered prompts retain `tool.name`, `tool_call_id`, function names, and `eos_token`. |
| **`TC007`** | **GRPO / RL Reward Group Variance** | Flags `NaN`/`Inf` verifier scores or excessive zero-variance prompt groups producing zero policy gradient. |

> **Real-World Production Catch (`TC003` → Merged Upstream)**
> `TC003` caught an in-place `num_items_in_batch = None` mutation that silently multiplied `eval_loss` by `world_size` (`8×` on 8 GPUs) with zero exceptions.
> Completely invisible on 1 GPU (`×1`), it silently corrupted `load_best_model_at_end` checkpoint selection and early-stopping thresholds in multi-GPU runs.
> Upstream fix merged in **[modelscope/ms-swift#10924](https://github.com/modelscope/ms-swift/pull/10924)** (issue [#10921](https://github.com/modelscope/ms-swift/issues/10921)).

---

## Installation

```bash
git clone https://github.com/RichardoMrMu/train-canary.git
cd train-canary
pip install -e .
```

Zero mandatory dependencies — works alongside any PyTorch / Transformers / TRL / ms-swift / verl environment without version conflicts.

---

## Quickstart

### 1. Run the Built-In Demo (Terminal + Dark HTML Report)

```bash
# Side-by-side comparison of a buggy vs fixed 8-GPU packed SFT+RL pipeline
train-canary demo --html preflight_report.html

# CI gate mode (exits with code 1 if any FAIL finding triggers)
train-canary demo --scenario buggy --json
```

### 2. Inspect a Dumped Training Batch JSON

```bash
train-canary inspect examples/sample_buggy_batch.json
```

### 3. Drop-In `Trainer` Callback (`HF Transformers` / `TRL` / `ms-swift`)

```python
from train_canary import TrainCanaryCallback

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    callbacks=[TrainCanaryCallback(tokenizer=tokenizer)],
)
trainer.train()  # Fails fast on rank 0 before step 0 if any silent bug is detected
```

### 4. Standalone Python API (Works with `torch.Tensor`, `np.ndarray`, or `list`)

```python
from train_canary import CanarySuite

report = CanarySuite().run_all(
    input_ids=batch["input_ids"],          # torch.Tensor or list[list[int]]
    labels=batch["labels"],
    position_ids=batch.get("position_ids"),
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
    loss_fn=my_compute_loss,
    per_token_losses=[2.0, 2.5, 1.5, 2.0],
    simulated_world_size=8,
)
report.assert_healthy()  # Raises CanaryFailure with actionable remediation
```

---

## Roadmap

- [x] `TC001`–`TC007` core silent-bug invariants (SFT, Packing, DDP, Grad-Accum, Tool Templates, GRPO)
- [x] Zero-dependency `TrainCanaryCallback` for `Transformers` / `TRL` / `ms-swift`
- [x] Terminal, JSON CI-gate, and self-contained dark HTML reports
- [ ] `TC008`: FlashAttention `cu_seqlens` / block-diagonal attention mask verification
- [ ] `TC009`: FSDP / DeepSpeed ZeRO rank-0 vs rank-N gradient-norm parity check
- [ ] PyPI release (`pip install train-canary`) & GitHub Action wrapper

## Contributing

Bug reports, real-world silent-training postmortems, and new `TCxxx` check proposals are very welcome! Run tests locally before opening a PR:

```bash
pip install -e ".[dev]" ruff
ruff check src tests && ruff format --check src tests
pytest -v
```

## License

[Apache-2.0](LICENSE) © 2026 [RichardoMrMu](https://github.com/RichardoMrMu)
