"""
Reference model log-probability caching.

Computes and stores the reference (initial SFT checkpoint) log-probabilities
for all preference pairs.  After caching the reference model is no longer
needed, freeing GPU memory for the training phase.
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from pathlib import Path
from typing import Callable, Optional

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


class TensorCache:
    """In-memory cache mapping dataset indices to pre-computed tensors.

    Tensors are stored in a flat dictionary and can be serialized to disk
    for fast reloading across runs.

    Args:
        tensors: Dictionary mapping string keys to :class:`torch.Tensor`
            values of shape ``(dataset_size, ...)``.
    """

    def __init__(self, tensors: dict[str, Tensor]) -> None:
        self.tensors = tensors

    def __getitem__(self, indices: Tensor) -> dict[str, Tensor]:
        """Index into the cache.

        Args:
            indices: 1-D integer tensor of sample indices.

        Returns:
            Dictionary with the same keys as :attr:`tensors`, each sliced
            by *indices*.
        """
        return {k: v[indices.long()] for k, v in self.tensors.items()}

    def to_disk(self, path: str) -> None:
        """Atomically save the cache to *path*."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(self.tensors, tmp)
        tmp.rename(path)
        logger.info("Cache saved to %s", path)

    @classmethod
    def from_disk(cls, path: str, device: torch.device | str = "cpu") -> TensorCache:
        """Load a previously saved cache.

        Args:
            path: Path to the saved cache file.
            device: Device to move loaded tensors onto.

        Returns:
            A new ``TensorCache`` instance.
        """
        raw = torch.load(path, map_location=device, weights_only=True)
        logger.info("Cache loaded from %s", path)
        return cls(raw)


def _compute_logprobs(
    logits: Tensor,
    labels: Tensor,
    average: bool,
) -> Tensor:
    """Compute per-sample log-probabilities from logits and labels.

    Args:
        logits: Model output logits ``(batch, seq_len, vocab)``.
        labels: Token-level labels ``(batch, seq_len)``; ``-100`` is masked.
        average: If ``True``, return mean per-token log-prob; else sum.

    Returns:
        Scalar log-prob per sample ``(batch,)``.
    """
    # Shift so that tokens < n predict n.
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    per_token = torch.gather(log_probs, 2, shift_labels.unsqueeze(2)).squeeze(2)

    # Mask out padding / prompt tokens.
    mask = shift_labels != -100
    per_token = per_token * mask

    if average:
        return per_token.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
    return per_token.sum(dim=-1)


@torch.no_grad()
def build_reference_logprobs_cache(
    model: torch.nn.Module,
    dataloader: DataLoader,
    dataset_size: int,
    device: torch.device | str,
    average_log_prob: bool = False,
    cache_path: Optional[str] = None,
) -> TensorCache:
    """Compute reference log-probs for the entire preference dataset.

    If *cache_path* is provided and already exists, the cache is loaded
    from disk rather than recomputed.

    Args:
        model: The reference (frozen) model.
        dataloader: DataLoader over the tokenized preference dataset.
        dataset_size: Total number of examples (used for pre-allocation).
        device: Compute device.
        average_log_prob: Whether to return average per-token log-probs.
        cache_path: Optional path to save/load the cache.

    Returns:
        A :class:`TensorCache` with ``reference_chosen_logps`` and
        ``reference_rejected_logps`` entries.
    """
    if cache_path and Path(cache_path).exists():
        logger.info("Loading cached reference logprobs from %s", cache_path)
        return TensorCache.from_disk(cache_path, device=device)

    logger.info("Computing reference logprobs for %d examples...", dataset_size)
    model.eval()

    chosen_logps = torch.zeros(dataset_size, device=device)
    rejected_logps = torch.zeros(dataset_size, device=device)

    for batch in tqdm(dataloader, desc="Reference logprobs"):
        indices = batch["index"].to(device)
        # Chosen forward pass.
        chosen_ids = batch["chosen_input_ids"].to(device)
        chosen_labels = batch["chosen_labels"].to(device)
        chosen_mask = batch["chosen_attention_mask"].to(device)

        chosen_out = model(input_ids=chosen_ids, attention_mask=chosen_mask)
        c_logps = _compute_logprobs(chosen_out.logits, chosen_labels, average_log_prob)
        chosen_logps[indices] = c_logps

        # Rejected forward pass.
        rejected_ids = batch["rejected_input_ids"].to(device)
        rejected_labels = batch["rejected_labels"].to(device)
        rejected_mask = batch["rejected_attention_mask"].to(device)

        rejected_out = model(input_ids=rejected_ids, attention_mask=rejected_mask)
        r_logps = _compute_logprobs(rejected_out.logits, rejected_labels, average_log_prob)
        rejected_logps[indices] = r_logps

    cache = TensorCache({
        "reference_chosen_logps": chosen_logps,
        "reference_rejected_logps": rejected_logps,
    })

    if cache_path:
        cache.to_disk(cache_path)

    logger.info("Reference logprob caching complete")
    return cache
