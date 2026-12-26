"""Drop-in Trainer callback compatible with HF Transformers, TRL, and ms-swift."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .checks import CanaryReport, CanarySuite
from .report import format_terminal


class TrainCanaryCallback:
    """Zero-dependency callback that runs preflight checks on the first training batch.

    Compatible with ``transformers.Trainer``, ``trl.SFTTrainer`` / ``GRPOTrainer``,
    and ``ms-swift`` trainers without importing ``transformers`` at module import time.
    """

    def __init__(
        self,
        *,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        tokenizer: Any = None,
        expect_prompt_masking: bool = True,
        raise_on_fail: bool = True,
        print_report: bool = True,
    ) -> None:
        self.eos_token_id = (
            eos_token_id
            if eos_token_id is not None
            else getattr(tokenizer, "eos_token_id", None)
        )
        self.pad_token_id = (
            pad_token_id
            if pad_token_id is not None
            else getattr(tokenizer, "pad_token_id", None)
        )
        self.expect_prompt_masking = expect_prompt_masking
        self.raise_on_fail = raise_on_fail
        self.print_report = print_report
        self.last_report: CanaryReport | None = None
        self._checked = False

    def check_batch(
        self,
        batch: Mapping[str, Any],
        *,
        title: str = "Trainer Step-0 Preflight",
    ) -> CanaryReport:
        """Inspect a collated batch dict containing ``input_ids`` and ``labels``."""
        suite = CanarySuite()
        report = suite.run_all(
            title=title,
            input_ids=batch["input_ids"],
            labels=batch["labels"],
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            position_ids=batch.get("position_ids"),
            reward_groups=batch.get("reward_groups"),
            expect_prompt_masking=self.expect_prompt_masking,
        )
        self.last_report = report
        self._checked = True
        if self.print_report:
            print(format_terminal(report))
        if self.raise_on_fail:
            report.assert_healthy()
        return report

    def on_train_begin(
        self,
        args: Any = None,
        state: Any = None,
        control: Any = None,
        **kwargs: Any,
    ) -> Any:
        """HF Trainer hook: inspects ``train_dataloader``'s first batch on rank 0."""
        if self._checked:
            return control
        is_main = getattr(state, "is_world_process_zero", True)
        if not is_main:
            return control
        dataloader = kwargs.get("train_dataloader")
        if dataloader is None:
            return control
        batch = next(iter(dataloader), None)
        if isinstance(batch, Mapping) and "input_ids" in batch and "labels" in batch:
            self.check_batch(batch)
        return control
