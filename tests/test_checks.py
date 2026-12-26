"""RED -> GREEN regression suite for every train-canary silent-bug detector."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from train_canary import (
    CanaryFailure,
    Severity,
    TrainCanaryCallback,
    check_ddp_loss_scaling,
    check_eos_not_masked,
    check_grad_accum_equivalence,
    check_grpo_reward_variance,
    check_label_mask_ratio,
    check_packed_position_ids,
    check_tool_template_roundtrip,
)
from train_canary.cli import build_demo_reports, main


def test_tc001_eos_masked_as_pad_fails_then_passes() -> None:
    eos_id = 2
    bad = check_eos_not_masked(
        [[10, 11, 20, eos_id]],
        [[-100, -100, 20, -100]],
        eos_token_id=eos_id,
        pad_token_id=eos_id,
    )
    assert bad.severity == Severity.FAIL
    assert "pad_token_id == eos_token_id" in bad.summary

    good = check_eos_not_masked(
        [[10, 11, 20, eos_id]],
        [[-100, -100, 20, eos_id]],
        eos_token_id=eos_id,
        pad_token_id=eos_id,
    )
    assert good.severity == Severity.PASS


def test_tc002_label_mask_leakage_and_all_masked() -> None:
    all_masked = check_label_mask_ratio([[-100, -100, -100]])
    assert all_masked.severity == Severity.FAIL

    no_prompt_mask = check_label_mask_ratio([[10, 11, 12, 13]])
    assert no_prompt_mask.severity == Severity.FAIL

    partial_trunc = check_label_mask_ratio([[-100, -100], [-100, 42]])
    assert partial_trunc.severity == Severity.WARN

    healthy = check_label_mask_ratio([[-100, -100, 20, 2]])
    assert healthy.severity == Severity.PASS


def test_tc003_ddp_loss_scale_8x_bug_ms_swift_10921() -> None:
    def buggy(losses, *, num_items_in_batch, num_processes):
        if num_items_in_batch is None:
            num_items_in_batch = len(losses)
        loss = sum(losses) / num_items_in_batch
        if num_items_in_batch is not None:
            loss *= num_processes
        return loss

    def fixed(losses, *, num_items_in_batch, num_processes):
        denom = len(losses) if num_items_in_batch is None else num_items_in_batch
        loss = sum(losses) / denom
        if num_items_in_batch is not None:
            loss *= num_processes
        return loss

    f_bad = check_ddp_loss_scaling(
        buggy, per_token_losses=[2.0, 2.5, 1.5, 2.0], simulated_world_size=8
    )
    assert f_bad.severity == Severity.FAIL
    assert f_bad.details["distortion_factor"] == pytest.approx(8.0)

    f_good = check_ddp_loss_scaling(
        fixed, per_token_losses=[2.0, 2.5, 1.5, 2.0], simulated_world_size=8
    )
    assert f_good.severity == Severity.PASS


def test_tc004_grad_accum_uneven_microbatch_drift() -> None:
    micros = [[4.0, 4.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]]
    f_bad = check_grad_accum_equivalence(
        micros,
        accum_step_fn=lambda mbs: sum(sum(m) / len(m) for m in mbs) / len(mbs),
    )
    assert f_bad.severity == Severity.FAIL

    f_good = check_grad_accum_equivalence(
        micros,
        accum_step_fn=lambda mbs: sum(sum(m) for m in mbs) / sum(len(m) for m in mbs),
    )
    assert f_good.severity == Severity.PASS


def test_tc005_packed_position_ids_reset() -> None:
    ids = [[10, 11, 2, 30, 31, 2]]
    assert (
        check_packed_position_ids(ids, None, eos_token_id=2).severity == Severity.FAIL
    )
    assert (
        check_packed_position_ids(ids, [[0, 1, 2, 3, 4, 5]], eos_token_id=2).severity
        == Severity.FAIL
    )
    assert (
        check_packed_position_ids(ids, [[0, 1, 2, 0, 1, 2]], eos_token_id=2).severity
        == Severity.PASS
    )


def test_tc006_tool_template_roundtrip() -> None:
    msgs = [
        {"role": "assistant", "tool_calls": [{"function": {"name": "search"}}]},
        {"role": "tool", "name": "search", "tool_call_id": "call_1", "content": "ok"},
    ]
    assert (
        check_tool_template_roundtrip(
            msgs, "assistant called search", eos_token="<eos>"
        ).severity
        == Severity.FAIL
    )
    assert (
        check_tool_template_roundtrip(
            msgs, "search call_1 <eos>", eos_token="<eos>"
        ).severity
        == Severity.PASS
    )


def test_tc007_grpo_reward_variance() -> None:
    nan_grp = check_grpo_reward_variance([[0.0, float("nan")]])
    assert nan_grp.severity == Severity.FAIL

    degenerate = check_grpo_reward_variance([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    assert degenerate.severity == Severity.FAIL

    mild_warn = check_grpo_reward_variance([[0.0, 0.0], [0.0, 1.0], [0.2, 0.8]])
    assert mild_warn.severity == Severity.WARN

    healthy = check_grpo_reward_variance([[0.0, 1.0, 0.5], [1.0, 0.0, 0.2]])
    assert healthy.severity == Severity.PASS


def test_trainer_callback_blocks_buggy_and_allows_healthy() -> None:
    tok = SimpleNamespace(eos_token_id=2, pad_token_id=2)
    cb = TrainCanaryCallback(tokenizer=tok, print_report=False)

    buggy_loader = [{"input_ids": [[10, 20, 2]], "labels": [[-100, 20, -100]]}]
    with pytest.raises(CanaryFailure):
        cb.on_train_begin(
            state=SimpleNamespace(is_world_process_zero=True),
            train_dataloader=buggy_loader,
        )

    cb_ok = TrainCanaryCallback(tokenizer=tok, print_report=False)
    good_loader = [{"input_ids": [[10, 20, 2]], "labels": [[-100, 20, 2]]}]
    cb_ok.on_train_begin(
        state=SimpleNamespace(is_world_process_zero=True), train_dataloader=good_loader
    )
    assert cb_ok.last_report is not None
    assert cb_ok.last_report.ok


def test_cli_demo_inspect_and_html_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    buggy, fixed = build_demo_reports()
    assert not buggy.ok
    assert len(buggy.failures) == 6
    assert len(buggy.warnings) == 1
    with pytest.raises(CanaryFailure):
        buggy.assert_healthy()
    assert fixed.ok
    assert len(fixed.passed) == 7

    html_out = tmp_path / "demo.html"
    assert main(["demo", "--scenario", "buggy", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["ok"] is False

    assert main(["demo", "--scenario", "fixed", "--html", str(html_out)]) == 0
    capsys.readouterr()
    assert html_out.exists()
    assert "SAFE TO LAUNCH" in html_out.read_text(encoding="utf-8")

    sample = (
        Path(__file__).resolve().parents[1] / "examples" / "sample_buggy_batch.json"
    )
    assert main(["inspect", str(sample), "--json"]) == 1
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["ok"] is False
    assert inspected["summary"]["fail"] == 3
