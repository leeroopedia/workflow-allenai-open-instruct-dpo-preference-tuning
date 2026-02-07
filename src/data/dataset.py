"""
Preference dataset loading and collation for DPO training.

Provides helpers to load HuggingFace preference datasets, apply
dataset mixing, and collate chosen/rejected pairs into padded batches.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch
from datasets import Dataset, load_dataset, concatenate_datasets
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

# Column name constants used throughout the pipeline.
INPUT_IDS_CHOSEN_KEY = "chosen_input_ids"
ATTENTION_MASK_CHOSEN_KEY = "chosen_attention_mask"
LABELS_CHOSEN_KEY = "chosen_labels"
INPUT_IDS_REJECTED_KEY = "rejected_input_ids"
ATTENTION_MASK_REJECTED_KEY = "rejected_attention_mask"
LABELS_REJECTED_KEY = "rejected_labels"


def load_preference_dataset(
    dataset_mixer_list: list[str],
    split: str = "train",
    seed: int = 42,
) -> Dataset:
    """Load and mix one or more preference datasets.

    ``dataset_mixer_list`` is a flat list of alternating dataset names and
    proportion strings, e.g. ``["org/dataset-a", "0.6", "org/dataset-b", "0.4"]``.

    Each dataset is expected to have ``chosen`` and ``rejected`` columns
    containing lists of message dicts (OpenAI chat format).

    Args:
        dataset_mixer_list: Alternating dataset identifiers and proportions.
        split: Which split to load (default ``"train"``).
        seed: Random seed for shuffling before proportion sampling.

    Returns:
        A single :class:`datasets.Dataset` with rows from all sources.
    """
    if len(dataset_mixer_list) % 2 != 0:
        raise ValueError(
            "dataset_mixer_list must contain alternating name/proportion pairs. "
            f"Got {len(dataset_mixer_list)} elements."
        )

    mixed_parts: list[Dataset] = []
    for i in range(0, len(dataset_mixer_list), 2):
        name = dataset_mixer_list[i]
        proportion = float(dataset_mixer_list[i + 1])

        logger.info("Loading dataset %s (proportion=%.2f)", name, proportion)
        ds = load_dataset(name, split=split)
        if proportion < 1.0:
            n_samples = max(1, int(len(ds) * proportion))
            ds = ds.shuffle(seed=seed).select(range(n_samples))
        mixed_parts.append(ds)

    if len(mixed_parts) == 1:
        return mixed_parts[0]
    return concatenate_datasets(mixed_parts).shuffle(seed=seed)


@dataclass
class PreferenceDataCollator:
    """Collate function for batching preference pairs.

    Pads chosen and rejected sequences to the same length within each batch,
    setting pad tokens to ``-100`` in labels so they are ignored by the loss.

    Args:
        tokenizer: Tokenizer used for padding token ID lookup.
        max_seq_length: Maximum sequence length; sequences are truncated.
    """

    tokenizer: PreTrainedTokenizer
    max_seq_length: int = 2048

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch: dict[str, list[torch.Tensor]] = {
            INPUT_IDS_CHOSEN_KEY: [],
            ATTENTION_MASK_CHOSEN_KEY: [],
            LABELS_CHOSEN_KEY: [],
            INPUT_IDS_REJECTED_KEY: [],
            ATTENTION_MASK_REJECTED_KEY: [],
            LABELS_REJECTED_KEY: [],
        }

        for feat in features:
            for key in batch:
                tensor = torch.tensor(feat[key][: self.max_seq_length], dtype=torch.long)
                batch[key].append(tensor)

        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        result: dict[str, torch.Tensor] = {}
        for key, tensors in batch.items():
            if "labels" in key:
                result[key] = pad_sequence(tensors, batch_first=True, padding_value=-100)
            elif "attention" in key:
                result[key] = pad_sequence(tensors, batch_first=True, padding_value=0)
            else:
                result[key] = pad_sequence(tensors, batch_first=True, padding_value=pad_id)

        # Store original indices for reference cache lookups.
        if "index" in features[0]:
            result["index"] = torch.tensor([f["index"] for f in features], dtype=torch.long)

        return result
