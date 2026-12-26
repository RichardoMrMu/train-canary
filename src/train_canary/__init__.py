"""train-canary: Zero-GPU silent-bug preflight & invariant guard for LLM training."""

from .callbacks import TrainCanaryCallback
from .checks import (
    CanaryFailure,
    CanaryReport,
    CanarySuite,
    Finding,
    Severity,
    check_ddp_loss_scaling,
    check_eos_not_masked,
    check_grad_accum_equivalence,
    check_grpo_reward_variance,
    check_label_mask_ratio,
    check_packed_position_ids,
    check_tool_template_roundtrip,
)

__all__ = [
    "CanaryFailure",
    "CanaryReport",
    "CanarySuite",
    "Finding",
    "Severity",
    "TrainCanaryCallback",
    "check_ddp_loss_scaling",
    "check_eos_not_masked",
    "check_grad_accum_equivalence",
    "check_grpo_reward_variance",
    "check_label_mask_ratio",
    "check_packed_position_ids",
    "check_tool_template_roundtrip",
]
__version__ = "0.1.0"
