"""Training loss implementations and shared utilities."""

from speculators.losses.real import (
    RealContext,
    RealLossOutput,
    compute_real_loss,
)
from speculators.losses.utils import (
    CompoundLossOutput,
    LossConfig,
    ce_loss,
    compound_loss,
    compound_loss_from_hidden,
    dflash_loss_decay,
    dpace_loss_decay,
    exp_loss_decay,
    js_div_loss,
    kl_div_loss,
    lk_hybrid_loss,
    loss_function,
    neg_log_acceptance_loss,
    real_loss,
    resolve_loss_config,
    reverse_kl_div_loss,
    tv_loss,
)

__all__ = [
    "CompoundLossOutput",
    "LossConfig",
    "RealContext",
    "RealLossOutput",
    "ce_loss",
    "compound_loss",
    "compound_loss_from_hidden",
    "compute_real_loss",
    "dflash_loss_decay",
    "dpace_loss_decay",
    "exp_loss_decay",
    "js_div_loss",
    "kl_div_loss",
    "lk_hybrid_loss",
    "loss_function",
    "neg_log_acceptance_loss",
    "real_loss",
    "resolve_loss_config",
    "reverse_kl_div_loss",
    "tv_loss",
]
