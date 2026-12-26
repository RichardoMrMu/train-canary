"""Core silent-bug detectors for LLM SFT / RL / distributed training pipelines.

All checks work with plain Python sequences OR PyTorch/NumPy tensors (via duck typing
`.tolist()`), so preflight runs in <1s on CPU with zero GPU requirement.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass
class Finding:
    check_id: str
    name: str
    severity: Severity
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    remediation: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


class CanaryFailure(RuntimeError):
    """Raised when one or more preflight checks fail."""

    def __init__(self, report: CanaryReport) -> None:
        self.report = report
        failed = [f"{f.check_id} ({f.name}): {f.summary}" for f in report.failures]
        super().__init__(
            f"train-canary detected {len(failed)} silent training bug(s):\n  - "
            + "\n  - ".join(failed)
        )


@dataclass
class CanaryReport:
    title: str
    findings: list[Finding] = field(default_factory=list)

    @property
    def failures(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == Severity.FAIL]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == Severity.WARN]

    @property
    def passed(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == Severity.PASS]

    @property
    def ok(self) -> bool:
        return len(self.failures) == 0

    def assert_healthy(self) -> None:
        if not self.ok:
            raise CanaryFailure(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "ok": self.ok,
            "summary": {
                "pass": len(self.passed),
                "warn": len(self.warnings),
                "fail": len(self.failures),
                "total": len(self.findings),
            },
            "findings": [f.to_dict() for f in self.findings],
        }


def _to_2d_int_list(arr: Any) -> list[list[int]]:
    """Normalize a 1D/2D Python sequence or Tensor/ndarray into list[list[int]]."""
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().tolist()
    elif hasattr(arr, "tolist"):
        arr = arr.tolist()
    if not arr:
        return []
    if isinstance(arr[0], (list, tuple)):
        return [[int(x) for x in row] for row in arr]
    return [[int(x) for x in arr]]


def check_eos_not_masked(
    input_ids: Any,
    labels: Any,
    *,
    eos_token_id: int | None,
    pad_token_id: int | None = None,
    ignore_index: int = -100,
) -> Finding:
    """TC001: Detect when EOS tokens are accidentally masked to ignore_index.

    Classic silent bug: pad_token_id == eos_token_id and collator runs
    `labels[labels == pad_token_id] = -100`, wiping out the model's stop signal.
    """
    if eos_token_id is None:
        return Finding(
            check_id="TC001",
            name="EOS Token Loss Masking",
            severity=Severity.FAIL,
            summary="eos_token_id is None; model cannot verify stop-token supervision.",
            remediation="Configure tokenizer.eos_token_id before building SFT batches.",
        )

    ids_2d = _to_2d_int_list(input_ids)
    lbl_2d = _to_2d_int_list(labels)
    total_samples = len(ids_2d)
    samples_with_eos = 0
    samples_with_supervised_eos = 0

    for ids_row, lbl_row in zip(ids_2d, lbl_2d):
        eos_positions = [i for i, tok in enumerate(ids_row) if tok == eos_token_id]
        if not eos_positions:
            continue
        samples_with_eos += 1
        if any(
            lbl_row[i] == eos_token_id and lbl_row[i] != ignore_index
            for i in eos_positions
        ):
            samples_with_supervised_eos += 1

    if samples_with_eos == 0:
        return Finding(
            check_id="TC001",
            name="EOS Token Loss Masking",
            severity=Severity.FAIL,
            summary=f"0/{total_samples} samples contain eos_token_id={eos_token_id} in input_ids.",
            details={"eos_token_id": eos_token_id, "samples": total_samples},
            remediation="Ensure chat template or dataset preprocessing appends eos_token to assistant turns.",
        )

    if samples_with_supervised_eos == 0:
        hint = (
            " Likely caused by pad_token_id == eos_token_id and masking all pad tokens in labels."
            if pad_token_id == eos_token_id
            else ""
        )
        return Finding(
            check_id="TC001",
            name="EOS Token Loss Masking",
            severity=Severity.FAIL,
            summary=(
                f"0/{samples_with_eos} EOS-bearing samples supervise eos_token_id={eos_token_id} "
                f"(all masked to {ignore_index}).{hint}"
            ),
            details={
                "eos_token_id": eos_token_id,
                "pad_token_id": pad_token_id,
                "samples_with_eos": samples_with_eos,
                "samples_with_supervised_eos": 0,
            },
            remediation="Mask padding via attention_mask == 0 (never `labels == pad_token_id`) or keep the first EOS token unmasked.",
        )

    return Finding(
        check_id="TC001",
        name="EOS Token Loss Masking",
        severity=Severity.PASS,
        summary=(
            f"{samples_with_supervised_eos}/{samples_with_eos} EOS-bearing samples "
            f"preserve active loss on eos_token_id={eos_token_id}."
        ),
        details={
            "eos_token_id": eos_token_id,
            "pad_token_id": pad_token_id,
            "samples_with_supervised_eos": samples_with_supervised_eos,
        },
    )


def check_label_mask_ratio(
    labels: Any,
    *,
    ignore_index: int = -100,
    expect_prompt_masking: bool = True,
) -> Finding:
    """TC002: Detect all-masked batches (NaN/zero-grad) or unmasked prompt leakage."""
    lbl_2d = _to_2d_int_list(labels)
    total = sum(len(r) for r in lbl_2d)
    if total == 0:
        return Finding(
            check_id="TC002",
            name="Label Mask Integrity",
            severity=Severity.FAIL,
            summary="Batch contains 0 label tokens.",
            remediation="Verify dataloader collation does not emit empty batches.",
        )

    ignored = sum(1 for r in lbl_2d for x in r if x == ignore_index)
    active = total - ignored
    ignored_ratio = ignored / total
    all_masked_rows = sum(1 for r in lbl_2d if all(x == ignore_index for x in r))

    if active == 0:
        return Finding(
            check_id="TC002",
            name="Label Mask Integrity",
            severity=Severity.FAIL,
            summary=f"100% of tokens ({total}/{total}) are masked to {ignore_index} -> guaranteed NaN loss or zero-grad step.",
            details={"total_tokens": total, "active_tokens": 0, "ignored_ratio": 1.0},
            remediation="Check truncation/max_length: long prompts may be pushing the entire assistant response past max_length.",
        )

    if expect_prompt_masking and ignored == 0:
        return Finding(
            check_id="TC002",
            name="Label Mask Integrity",
            severity=Severity.FAIL,
            summary=f"0% of tokens ({total}) are masked to {ignore_index}; SFT loss is likely leaking onto user/system prompts.",
            details={
                "total_tokens": total,
                "active_tokens": active,
                "ignored_ratio": 0.0,
            },
            remediation="Mask prompt/system tokens to -100 (e.g. DataCollatorForCompletionOnlyLM / assistant_only_loss=True).",
        )

    if all_masked_rows > 0:
        return Finding(
            check_id="TC002",
            name="Label Mask Integrity",
            severity=Severity.WARN,
            summary=(
                f"{all_masked_rows}/{len(lbl_2d)} samples have 0 active tokens (likely truncated before assistant reply); "
                f"batch ignored ratio={ignored_ratio:.1%}."
            ),
            details={
                "total_tokens": total,
                "active_tokens": active,
                "ignored_ratio": round(ignored_ratio, 4),
                "all_masked_rows": all_masked_rows,
            },
            remediation="Filter or increase max_length for over-long prompt samples to avoid wasted compute and uneven DDP token counts.",
        )

    return Finding(
        check_id="TC002",
        name="Label Mask Integrity",
        severity=Severity.PASS,
        summary=f"Active supervised tokens: {active}/{total} ({1 - ignored_ratio:.1%}); ignored (-100): {ignored_ratio:.1%}.",
        details={
            "total_tokens": total,
            "active_tokens": active,
            "ignored_ratio": round(ignored_ratio, 4),
        },
    )


def check_ddp_loss_scaling(
    loss_fn: Callable[..., float],
    *,
    per_token_losses: Sequence[float],
    simulated_world_size: int = 8,
    rtol: float = 1e-4,
) -> Finding:
    """TC003: Detect silent DDP × world_size loss distortion when num_items_in_batch is None.

    Inspired by modelscope/ms-swift#10921:
    - Case A (num_items_in_batch=None, e.g. eval / legacy prediction_step):
      loss must equal local mean regardless of world_size (1 vs 8).
    - Case B (num_items_in_batch=global_tokens, e.g. training_step with average_tokens_across_devices=True):
      loss must equal (sum(per_token_losses) / global_tokens) * world_size.
    """
    if not per_token_losses:
        return Finding(
            check_id="TC003",
            name="DDP / num_items_in_batch Loss Scaling",
            severity=Severity.FAIL,
            summary="per_token_losses cannot be empty.",
        )

    local_tokens = len(per_token_losses)
    local_sum = float(sum(per_token_losses))
    expected_local_mean = local_sum / local_tokens
    global_tokens = local_tokens * simulated_world_size
    expected_global_scaled = (local_sum / global_tokens) * simulated_world_size

    loss_none_ws1 = float(
        loss_fn(per_token_losses, num_items_in_batch=None, num_processes=1)
    )
    loss_none_wsN = float(
        loss_fn(
            per_token_losses,
            num_items_in_batch=None,
            num_processes=simulated_world_size,
        )
    )
    loss_global_wsN = float(
        loss_fn(
            per_token_losses,
            num_items_in_batch=global_tokens,
            num_processes=simulated_world_size,
        )
    )

    none_ratio = (
        loss_none_wsN / expected_local_mean if expected_local_mean else float("inf")
    )
    none_ok = math.isclose(
        loss_none_ws1, expected_local_mean, rel_tol=rtol
    ) and math.isclose(loss_none_wsN, expected_local_mean, rel_tol=rtol)
    global_ok = math.isclose(loss_global_wsN, expected_global_scaled, rel_tol=rtol)

    if not none_ok or not global_ok:
        reasons = []
        if not none_ok:
            reasons.append(
                f"num_items_in_batch=None at world_size={simulated_world_size} returned {loss_none_wsN:.4f} "
                f"instead of local mean {expected_local_mean:.4f} ({none_ratio:.2f}x distortion)"
            )
        if not global_ok:
            reasons.append(
                f"num_items_in_batch={global_tokens} returned {loss_global_wsN:.4f} "
                f"instead of {expected_global_scaled:.4f}"
            )
        return Finding(
            check_id="TC003",
            name="DDP / num_items_in_batch Loss Scaling",
            severity=Severity.FAIL,
            summary="; ".join(reasons) + ".",
            details={
                "world_size": simulated_world_size,
                "expected_local_mean": round(expected_local_mean, 6),
                "loss_none_ws1": round(loss_none_ws1, 6),
                "loss_none_wsN": round(loss_none_wsN, 6),
                "distortion_factor": round(none_ratio, 4),
                "loss_global_wsN": round(loss_global_wsN, 6),
            },
            remediation=(
                "Do not mutate the `num_items_in_batch` parameter in-place when it is None; "
                "use a separate local `denom` variable so `loss *= num_processes` only fires when global tokens were supplied."
            ),
        )

    return Finding(
        check_id="TC003",
        name="DDP / num_items_in_batch Loss Scaling",
        severity=Severity.PASS,
        summary=(
            f"Exact parity across world_size=1 and world_size={simulated_world_size}: "
            f"None-path={loss_none_wsN:.4f} (1.00x), global-path={loss_global_wsN:.4f}."
        ),
        details={
            "world_size": simulated_world_size,
            "loss_none_ws1": round(loss_none_ws1, 6),
            "loss_none_wsN": round(loss_none_wsN, 6),
            "loss_global_wsN": round(loss_global_wsN, 6),
        },
    )


def check_grad_accum_equivalence(
    microbatch_losses: Sequence[Sequence[float]],
    *,
    accum_step_fn: Callable[[Sequence[Sequence[float]]], float],
    rtol: float = 1e-3,
) -> Finding:
    """TC004: Verify gradient accumulation matches true token-weighted full-batch mean.

    Catches the infamous HuggingFace/SFT bug where averaging per-microbatch means
    over uneven response lengths over-weights short responses.
    """
    flat = [x for mb in microbatch_losses for x in mb]
    if not flat:
        return Finding(
            check_id="TC004",
            name="Grad-Accum Token Equivalence",
            severity=Severity.FAIL,
            summary="No active tokens provided across microbatches.",
        )

    true_token_mean = sum(flat) / len(flat)
    reported = float(accum_step_fn(microbatch_losses))
    rel_err = abs(reported - true_token_mean) / max(abs(true_token_mean), 1e-12)

    if rel_err > rtol:
        return Finding(
            check_id="TC004",
            name="Grad-Accum Token Equivalence",
            severity=Severity.FAIL,
            summary=(
                f"Grad-accum loss {reported:.4f} drifts {rel_err:.1%} from true token-weighted mean "
                f"{true_token_mean:.4f} across uneven microbatches {[len(m) for m in microbatch_losses]}."
            ),
            details={
                "microbatch_token_counts": [len(m) for m in microbatch_losses],
                "true_token_mean": round(true_token_mean, 6),
                "reported_accum_loss": round(reported, 6),
                "relative_error": round(rel_err, 4),
            },
            remediation="Sum token losses across microbatches and divide by total active `num_items_in_batch` instead of averaging per-microbatch means.",
        )

    return Finding(
        check_id="TC004",
        name="Grad-Accum Token Equivalence",
        severity=Severity.PASS,
        summary=(
            f"Grad-accum loss {reported:.4f} matches true token-weighted mean "
            f"{true_token_mean:.4f} (rel_err={rel_err:.2e})."
        ),
        details={
            "microbatch_token_counts": [len(m) for m in microbatch_losses],
            "true_token_mean": round(true_token_mean, 6),
            "reported_accum_loss": round(reported, 6),
        },
    )


def check_packed_position_ids(
    input_ids: Any,
    position_ids: Any | None,
    *,
    eos_token_id: int,
) -> Finding:
    """TC005: Detect packed multi-sample sequences that forget to reset position_ids."""
    ids_2d = _to_2d_int_list(input_ids)
    packed_boundaries: list[tuple[int, int]] = []
    for row_idx, row in enumerate(ids_2d):
        for pos in range(len(row) - 1):
            if row[pos] == eos_token_id and row[pos + 1] != eos_token_id:
                packed_boundaries.append((row_idx, pos + 1))

    if not packed_boundaries:
        return Finding(
            check_id="TC005",
            name="Packed Sequence Position Reset",
            severity=Severity.PASS,
            summary="No intra-row packed EOS boundaries detected (single-sample rows).",
        )

    if position_ids is None:
        return Finding(
            check_id="TC005",
            name="Packed Sequence Position Reset",
            severity=Severity.FAIL,
            summary=(
                f"Detected {len(packed_boundaries)} packed sample boundary(s) after eos_token_id={eos_token_id}, "
                "but position_ids is None (RoPE will carry monotonic positions across unrelated documents)."
            ),
            details={"packed_boundaries": packed_boundaries},
            remediation="Pass explicit `position_ids` that reset to 0 at each packed document boundary (and FlashAttention cu_seqlens / block mask).",
        )

    pos_2d = _to_2d_int_list(position_ids)
    unreset = [
        (r, p, pos_2d[r][p])
        for (r, p) in packed_boundaries
        if r < len(pos_2d) and p < len(pos_2d[r]) and pos_2d[r][p] != 0
    ]
    if unreset:
        return Finding(
            check_id="TC005",
            name="Packed Sequence Position Reset",
            severity=Severity.FAIL,
            summary=(
                f"{len(unreset)}/{len(packed_boundaries)} packed document boundary(s) did not reset "
                f"position_ids to 0 (first leak: row={unreset[0][0]}, col={unreset[0][1]}, pos_id={unreset[0][2]})."
            ),
            details={"unreset_boundaries": unreset},
            remediation="Reset `position_ids` to 0 immediately after each packed sequence EOS separator.",
        )

    return Finding(
        check_id="TC005",
        name="Packed Sequence Position Reset",
        severity=Severity.PASS,
        summary=f"All {len(packed_boundaries)} packed document boundary(s) cleanly reset position_ids to 0.",
        details={"packed_boundaries": len(packed_boundaries)},
    )


def check_tool_template_roundtrip(
    messages: Sequence[dict[str, Any]],
    rendered_text: str,
    *,
    eos_token: str | None = None,
) -> Finding:
    """TC006: Verify chat-template rendering preserves tool names, call IDs, and EOS."""
    missing: list[str] = []
    for msg in messages:
        role = msg.get("role")
        if role == "tool":
            name = msg.get("name")
            call_id = msg.get("tool_call_id")
            if name and str(name) not in rendered_text:
                missing.append(f"tool.name='{name}'")
            if call_id and str(call_id) not in rendered_text:
                missing.append(f"tool_call_id='{call_id}'")
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            fn_name = fn.get("name")
            if fn_name and str(fn_name) not in rendered_text:
                missing.append(f"tool_call.function.name='{fn_name}'")

    if eos_token and eos_token not in rendered_text:
        missing.append(f"eos_token='{eos_token}'")

    if missing:
        return Finding(
            check_id="TC006",
            name="Tool-Call Template Roundtrip",
            severity=Severity.FAIL,
            summary=f"Rendered training prompt silently dropped {len(missing)} required field(s): {', '.join(missing)}.",
            details={"missing_fields": missing},
            remediation="Inspect dataset preprocessor / chat template to preserve tool response `name`, `tool_call_id`, and `eos_token`.",
        )

    return Finding(
        check_id="TC006",
        name="Tool-Call Template Roundtrip",
        severity=Severity.PASS,
        summary="Chat template preserved all tool call names, tool_call_ids, and EOS marker.",
    )


def check_grpo_reward_variance(
    reward_groups: Sequence[Sequence[float]],
    *,
    zero_var_fail_ratio: float = 0.5,
    eps: float = 1e-8,
) -> Finding:
    """TC007: Detect GRPO / RLVR degenerate reward groups with zero variance or NaN/Inf.

    In group-relative RL (GRPO / RLOO / Reinforce++), a prompt group whose rollouts
    all receive identical rewards produces zero advantage and zero policy gradient.
    """
    if not reward_groups:
        return Finding(
            check_id="TC007",
            name="GRPO / RL Reward Group Variance",
            severity=Severity.FAIL,
            summary="No reward groups provided.",
        )

    non_finite = 0
    zero_var_groups = 0
    for grp in reward_groups:
        if any(not math.isfinite(float(r)) for r in grp):
            non_finite += 1
            continue
        if len(grp) <= 1:
            zero_var_groups += 1
            continue
        mean = sum(grp) / len(grp)
        var = sum((r - mean) ** 2 for r in grp) / len(grp)
        if math.sqrt(var) <= eps:
            zero_var_groups += 1

    if non_finite > 0:
        return Finding(
            check_id="TC007",
            name="GRPO / RL Reward Group Variance",
            severity=Severity.FAIL,
            summary=f"{non_finite}/{len(reward_groups)} reward group(s) contain NaN or Inf rewards.",
            details={
                "non_finite_groups": non_finite,
                "total_groups": len(reward_groups),
            },
            remediation="Sanitize reward verifier outputs and clamp non-finite scores before advantage normalization.",
        )

    ratio = zero_var_groups / len(reward_groups)
    if ratio >= zero_var_fail_ratio:
        return Finding(
            check_id="TC007",
            name="GRPO / RL Reward Group Variance",
            severity=Severity.FAIL,
            summary=(
                f"{zero_var_groups}/{len(reward_groups)} ({ratio:.0%}) GRPO groups have zero reward variance "
                "-> silent zero-advantage steps wasting rollout compute."
            ),
            details={
                "zero_variance_groups": zero_var_groups,
                "total_groups": len(reward_groups),
                "zero_variance_ratio": round(ratio, 4),
            },
            remediation="Check reward parser / format verifier strictness, sampling temperature, or enable dynamic sampling to filter degenerate groups.",
        )

    if zero_var_groups > 0:
        return Finding(
            check_id="TC007",
            name="GRPO / RL Reward Group Variance",
            severity=Severity.WARN,
            summary=f"{zero_var_groups}/{len(reward_groups)} ({ratio:.0%}) GRPO groups have zero reward variance.",
            details={
                "zero_variance_groups": zero_var_groups,
                "total_groups": len(reward_groups),
                "zero_variance_ratio": round(ratio, 4),
            },
        )

    return Finding(
        check_id="TC007",
        name="GRPO / RL Reward Group Variance",
        severity=Severity.PASS,
        summary=f"All {len(reward_groups)}/{len(reward_groups)} GRPO reward groups have healthy non-zero variance.",
        details={"total_groups": len(reward_groups), "zero_variance_groups": 0},
    )


class CanarySuite:
    """Orchestrates all preflight checks into a single CanaryReport."""

    def run_all(
        self,
        *,
        title: str = "LLM Training Preflight Report",
        input_ids: Any,
        labels: Any,
        eos_token_id: int | None,
        pad_token_id: int | None = None,
        position_ids: Any | None = None,
        loss_fn: Callable[..., float] | None = None,
        per_token_losses: Sequence[float] | None = None,
        simulated_world_size: int = 8,
        microbatch_losses: Sequence[Sequence[float]] | None = None,
        accum_step_fn: Callable[[Sequence[Sequence[float]]], float] | None = None,
        tool_messages: Sequence[dict[str, Any]] | None = None,
        rendered_prompt: str | None = None,
        eos_token: str | None = None,
        reward_groups: Sequence[Sequence[float]] | None = None,
        expect_prompt_masking: bool = True,
    ) -> CanaryReport:
        report = CanaryReport(title=title)
        report.findings.append(
            check_eos_not_masked(
                input_ids,
                labels,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            )
        )
        report.findings.append(
            check_label_mask_ratio(labels, expect_prompt_masking=expect_prompt_masking)
        )
        if loss_fn is not None and per_token_losses is not None:
            report.findings.append(
                check_ddp_loss_scaling(
                    loss_fn,
                    per_token_losses=per_token_losses,
                    simulated_world_size=simulated_world_size,
                )
            )
        if microbatch_losses is not None and accum_step_fn is not None:
            report.findings.append(
                check_grad_accum_equivalence(
                    microbatch_losses, accum_step_fn=accum_step_fn
                )
            )
        if eos_token_id is not None:
            report.findings.append(
                check_packed_position_ids(
                    input_ids, position_ids, eos_token_id=eos_token_id
                )
            )
        if tool_messages is not None and rendered_prompt is not None:
            report.findings.append(
                check_tool_template_roundtrip(
                    tool_messages, rendered_prompt, eos_token=eos_token
                )
            )
        if reward_groups is not None:
            report.findings.append(check_grpo_reward_variance(reward_groups))
        return report
