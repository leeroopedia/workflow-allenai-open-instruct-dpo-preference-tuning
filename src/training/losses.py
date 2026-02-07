"""
DPO loss functions.

Implements the standard DPO loss, length-normalized DPO (dpo_norm),
SimPO (reference-free), and WPO (weighted) variants.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from src.training.reference_cache import TensorCache


def dpo_loss(
    policy_chosen_logps: Tensor,
    policy_rejected_logps: Tensor,
    reference_chosen_logps: Tensor,
    reference_rejected_logps: Tensor,
    beta: float,
    label_smoothing: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Standard DPO loss (Rafailov et al., 2023).

    Optimises the policy so that chosen responses are preferred over
    rejected responses relative to a frozen reference model.

    Args:
        policy_chosen_logps: Log-probs of chosen responses under the policy.
        policy_rejected_logps: Log-probs of rejected responses under the policy.
        reference_chosen_logps: Log-probs of chosen under the reference model.
        reference_rejected_logps: Log-probs of rejected under the reference.
        beta: Temperature controlling deviation from the reference policy.
        label_smoothing: Optional conservative DPO label smoothing.

    Returns:
        ``(losses, chosen_rewards, rejected_rewards)`` — per-sample loss
        and implicit reward scores.
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps
    logits = pi_logratios - ref_logratios

    losses = (
        -F.logsigmoid(beta * logits) * (1 - label_smoothing)
        - F.logsigmoid(-beta * logits) * label_smoothing
    )
    chosen_rewards = (beta * (policy_chosen_logps - reference_chosen_logps)).detach()
    rejected_rewards = (beta * (policy_rejected_logps - reference_rejected_logps)).detach()

    return losses, chosen_rewards, rejected_rewards


def dpo_norm_loss(
    policy_chosen_logps: Tensor,
    policy_rejected_logps: Tensor,
    reference_chosen_logps: Tensor,
    reference_rejected_logps: Tensor,
    beta: float,
    label_smoothing: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Length-normalized DPO loss (SimPO-style normalization with reference).

    Identical to :func:`dpo_loss` but expects *average* (per-token)
    log-probabilities rather than sequence sums.  This normalizes for
    response length, preventing the model from preferring shorter outputs.

    Args:
        policy_chosen_logps: Average per-token log-probs (chosen, policy).
        policy_rejected_logps: Average per-token log-probs (rejected, policy).
        reference_chosen_logps: Average per-token log-probs (chosen, reference).
        reference_rejected_logps: Average per-token log-probs (rejected, reference).
        beta: Temperature.
        label_smoothing: Conservative label smoothing.

    Returns:
        ``(losses, chosen_rewards, rejected_rewards)``.
    """
    return dpo_loss(
        policy_chosen_logps,
        policy_rejected_logps,
        reference_chosen_logps,
        reference_rejected_logps,
        beta,
        label_smoothing,
    )


def simpo_loss(
    policy_chosen_logps: Tensor,
    policy_rejected_logps: Tensor,
    beta: float,
    gamma_beta_ratio: float = 0.5,
    label_smoothing: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """SimPO loss — reference-free preference optimisation.

    Does not require a reference model; the margin is controlled directly
    by ``gamma_beta_ratio``.

    Args:
        policy_chosen_logps: Average per-token log-probs (chosen).
        policy_rejected_logps: Average per-token log-probs (rejected).
        beta: Temperature.
        gamma_beta_ratio: Target reward margin expressed as ``gamma / beta``.
        label_smoothing: Conservative label smoothing.

    Returns:
        ``(losses, chosen_rewards, rejected_rewards)`` — rewards are the
        raw log-probs scaled by ``beta`` (no reference baseline).
    """
    logits = policy_chosen_logps - policy_rejected_logps - gamma_beta_ratio

    losses = (
        -F.logsigmoid(beta * logits) * (1 - label_smoothing)
        - F.logsigmoid(-beta * logits) * label_smoothing
    )
    chosen_rewards = (beta * policy_chosen_logps).detach()
    rejected_rewards = (beta * policy_rejected_logps).detach()

    return losses, chosen_rewards, rejected_rewards


def wpo_loss(
    policy_chosen_logps: Tensor,
    policy_rejected_logps: Tensor,
    reference_chosen_logps: Tensor,
    reference_rejected_logps: Tensor,
    beta: float,
    label_smoothing: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Weighted Preference Optimization loss.

    Weights the standard DPO loss by the policy's confidence on the
    chosen response, encouraging the model to focus on examples it is
    less certain about.

    Args:
        policy_chosen_logps: Log-probs of chosen responses under the policy.
        policy_rejected_logps: Log-probs of rejected responses under the policy.
        reference_chosen_logps: Log-probs of chosen under the reference.
        reference_rejected_logps: Log-probs of rejected under the reference.
        beta: Temperature.
        label_smoothing: Conservative label smoothing.

    Returns:
        ``(losses, chosen_rewards, rejected_rewards)``.
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps
    logits = pi_logratios - ref_logratios

    raw_losses = (
        -F.logsigmoid(beta * logits) * (1 - label_smoothing)
        - F.logsigmoid(-beta * logits) * label_smoothing
    )

    # Weight by policy confidence on the chosen response.
    weights = F.softmax(policy_chosen_logps, dim=0)
    losses = raw_losses * weights * len(weights)

    chosen_rewards = (beta * (policy_chosen_logps - reference_chosen_logps)).detach()
    rejected_rewards = (beta * (policy_rejected_logps - reference_rejected_logps)).detach()

    return losses, chosen_rewards, rejected_rewards


def compute_loss(
    loss_type: str,
    beta: float,
    policy_chosen_logps: Tensor,
    policy_rejected_logps: Tensor,
    reference_cache: Optional[TensorCache],
    batch: dict[str, Tensor],
    gamma_beta_ratio: float = 0.5,
    label_smoothing: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Dispatch to the correct loss function based on ``loss_type``.

    Args:
        loss_type: One of ``"dpo"``, ``"dpo_norm"``, ``"simpo"``, ``"wpo"``.
        beta: DPO temperature parameter.
        policy_chosen_logps: Policy model chosen log-probs.
        policy_rejected_logps: Policy model rejected log-probs.
        reference_cache: Cached reference model log-probs (``None`` for SimPO).
        batch: Current batch dict, must contain ``"index"`` for cache lookup.
        gamma_beta_ratio: Gamma/beta ratio for SimPO.
        label_smoothing: Label smoothing coefficient.

    Returns:
        ``(losses, chosen_rewards, rejected_rewards)``.
    """
    if loss_type == "simpo":
        return simpo_loss(
            policy_chosen_logps,
            policy_rejected_logps,
            beta,
            gamma_beta_ratio,
            label_smoothing,
        )

    assert reference_cache is not None, f"Loss type '{loss_type}' requires reference cache"
    cached = reference_cache[batch["index"]]
    ref_chosen_logps = cached["reference_chosen_logps"]
    ref_rejected_logps = cached["reference_rejected_logps"]

    loss_fn = {
        "dpo": dpo_loss,
        "dpo_norm": dpo_norm_loss,
        "wpo": wpo_loss,
    }[loss_type]

    return loss_fn(
        policy_chosen_logps,
        policy_rejected_logps,
        ref_chosen_logps,
        ref_rejected_logps,
        beta,
        label_smoothing,
    )
