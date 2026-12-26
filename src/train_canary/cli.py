"""CLI entry point and built-in side-by-side silent-bug demo for train-canary."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .checks import CanaryReport, CanarySuite
from .report import format_terminal, write_html


def _buggy_ddp_loss(
    per_token_losses: Sequence[float],
    *,
    num_items_in_batch: int | None,
    num_processes: int,
) -> float:
    """Reproduces the real-world ms-swift#10921 in-place mutation bug."""
    if num_items_in_batch is None:
        num_items_in_batch = len(per_token_losses)  # BUG: overwrites parameter!
    loss = sum(per_token_losses) / num_items_in_batch
    if (
        num_items_in_batch is not None
    ):  # BUG: now always True -> scales eval loss by world_size!
        loss *= num_processes
    return loss


def _fixed_ddp_loss(
    per_token_losses: Sequence[float],
    *,
    num_items_in_batch: int | None,
    num_processes: int,
) -> float:
    """Fixed loss_scale path: keeps num_items_in_batch untouched via separate denom."""
    denom = len(per_token_losses) if num_items_in_batch is None else num_items_in_batch
    loss = sum(per_token_losses) / denom
    if num_items_in_batch is not None:
        loss *= num_processes
    return loss


def _buggy_grad_accum(microbatches: Sequence[Sequence[float]]) -> float:
    """BUG: Averages per-microbatch means instead of weighting by token count."""
    return sum(sum(mb) / len(mb) for mb in microbatches) / len(microbatches)


def _fixed_grad_accum(microbatches: Sequence[Sequence[float]]) -> float:
    """Fixed: Normalizes by total active tokens across all microbatches."""
    total_tokens = sum(len(mb) for mb in microbatches)
    return sum(sum(mb) for mb in microbatches) / total_tokens


def build_demo_reports() -> tuple[CanaryReport, CanaryReport]:
    suite = CanarySuite()
    eos_id = 2
    tool_msgs = [
        {"role": "user", "content": "Check GPU memory"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "call_99", "function": {"name": "get_gpu_stats"}}],
        },
        {
            "role": "tool",
            "name": "get_gpu_stats",
            "tool_call_id": "call_99",
            "content": "{'free_gb': 72}",
        },
    ]

    # Scenario 1: Realistic buggy 8-GPU packed SFT+RL pipeline (runs with 0 exceptions!)
    buggy = suite.run_all(
        title="Scenario A: Buggy 8-GPU Packed SFT+RL Pipeline (0 Crashes, 6 FAIL + 1 WARN)",
        input_ids=[
            [10, 11, 12, 20, 21, eos_id, 30, 31, 40, eos_id],
            [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        ],
        labels=[
            [10, 11, 12, 20, 21, -100, 30, 31, 40, -100],
            [-100, -100, -100, -100, -100, -100, -100, -100, -100, -100],
        ],
        eos_token_id=eos_id,
        pad_token_id=eos_id,
        position_ids=[
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        ],
        loss_fn=_buggy_ddp_loss,
        per_token_losses=[2.0, 2.5, 1.5, 2.0],
        simulated_world_size=8,
        microbatch_losses=[[4.0, 4.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        accum_step_fn=_buggy_grad_accum,
        tool_messages=tool_msgs,
        rendered_prompt=(
            "<user>Check GPU memory</user>"
            "<assistant>call get_gpu_stats</assistant>"
            "<tool>{'free_gb': 72}</tool>"
        ),
        eos_token="<|im_end|>",
        reward_groups=[
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
        ],
    )

    # Scenario 2: Fixed pipeline passing every invariant cleanly
    fixed = suite.run_all(
        title="Scenario B: Fixed 8-GPU Packed SFT+RL Pipeline (7/7 Invariants Verified)",
        input_ids=[[10, 11, 12, 20, 21, eos_id, 30, 31, 40, eos_id]],
        labels=[[-100, -100, -100, 20, 21, eos_id, -100, -100, 40, eos_id]],
        eos_token_id=eos_id,
        pad_token_id=eos_id,
        position_ids=[[0, 1, 2, 3, 4, 5, 0, 1, 2, 3]],
        loss_fn=_fixed_ddp_loss,
        per_token_losses=[2.0, 2.5, 1.5, 2.0],
        simulated_world_size=8,
        microbatch_losses=[[4.0, 4.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        accum_step_fn=_fixed_grad_accum,
        tool_messages=tool_msgs,
        rendered_prompt=(
            "<user>Check GPU memory</user>"
            "<assistant>call get_gpu_stats id=call_99</assistant>"
            "<tool name='get_gpu_stats' tool_call_id='call_99'>{'free_gb': 72}</tool><|im_end|>"
        ),
        eos_token="<|im_end|>",
        reward_groups=[[0.0, 1.0, 0.5, 0.0], [1.0, 0.0, 0.2, 0.8]],
    )
    return buggy, fixed


def inspect_batch_file(path: str | Path) -> CanaryReport:
    """Load a dumped batch JSON file and run all applicable preflight checks."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    suite = CanarySuite()
    return suite.run_all(
        title=payload.get("title", f"Batch Inspection: {Path(path).name}"),
        input_ids=payload["input_ids"],
        labels=payload["labels"],
        eos_token_id=payload.get("eos_token_id"),
        pad_token_id=payload.get("pad_token_id"),
        position_ids=payload.get("position_ids"),
        tool_messages=payload.get("tool_messages"),
        rendered_prompt=payload.get("rendered_prompt"),
        eos_token=payload.get("eos_token"),
        reward_groups=payload.get("reward_groups"),
        expect_prompt_masking=payload.get("expect_prompt_masking", True),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="train-canary",
        description="Zero-GPU silent-bug preflight & invariant guard for LLM training.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser(
        "demo", help="Run built-in buggy vs fixed LLM preflight demo."
    )
    demo_p.add_argument(
        "--scenario",
        choices=["both", "buggy", "fixed"],
        default="both",
        help="Which demo scenario to run (default: both).",
    )
    demo_p.add_argument(
        "--json", action="store_true", dest="as_json", help="Emit JSON output."
    )
    demo_p.add_argument(
        "--html",
        type=str,
        default=None,
        help="Write self-contained HTML report to path.",
    )

    insp_p = sub.add_parser(
        "inspect", help="Inspect a dumped training batch JSON file."
    )
    insp_p.add_argument(
        "batch_json", type=str, help="Path to JSON file with input_ids and labels."
    )
    insp_p.add_argument(
        "--json", action="store_true", dest="as_json", help="Emit JSON output."
    )
    insp_p.add_argument(
        "--html",
        type=str,
        default=None,
        help="Write self-contained HTML report to path.",
    )

    args = parser.parse_args(argv)
    if args.command == "demo":
        buggy, fixed = build_demo_reports()
        selected = (
            [buggy, fixed]
            if args.scenario == "both"
            else ([buggy] if args.scenario == "buggy" else [fixed])
        )
        if args.html:
            out = write_html(selected, args.html)
            if not args.as_json:
                print(f"HTML report written to: {out.resolve()}")
        if args.as_json:
            print(json.dumps([r.to_dict() for r in selected], indent=2))
        else:
            for rep in selected:
                print(format_terminal(rep))
        if args.scenario == "buggy":
            return 0 if buggy.ok else 1
        if args.scenario == "fixed":
            return 0 if fixed.ok else 1
        return 0

    if args.command == "inspect":
        rep = inspect_batch_file(args.batch_json)
        if args.html:
            out = write_html([rep], args.html)
            if not args.as_json:
                print(f"HTML report written to: {out.resolve()}")
        if args.as_json:
            print(json.dumps(rep.to_dict(), indent=2))
        else:
            print(format_terminal(rep))
        return 0 if rep.ok else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
