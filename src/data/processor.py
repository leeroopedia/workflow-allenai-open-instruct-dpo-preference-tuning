"""
Tokenization and preprocessing for preference datasets.

Applies chat templates to chosen/rejected message pairs and creates
token-level labels with prompt masking.
"""

from __future__ import annotations

import logging
from typing import Any

from datasets import Dataset
from transformers import PreTrainedTokenizer

from src.data.dataset import (
    ATTENTION_MASK_CHOSEN_KEY,
    ATTENTION_MASK_REJECTED_KEY,
    INPUT_IDS_CHOSEN_KEY,
    INPUT_IDS_REJECTED_KEY,
    LABELS_CHOSEN_KEY,
    LABELS_REJECTED_KEY,
)

logger = logging.getLogger(__name__)


class PreferenceDatasetProcessor:
    """Tokenizes preference data and creates training-ready columns.

    For each example the processor:
    1. Tokenizes the prompt (all messages except the last assistant turn).
    2. Tokenizes the full chosen conversation.
    3. Tokenizes the full rejected conversation.
    4. Creates labels where prompt tokens are masked with ``-100``.

    Args:
        tokenizer: HuggingFace tokenizer with a chat template.
        max_seq_length: Maximum token length; longer sequences are discarded.
        max_prompt_token_length: Optional upper bound on prompt length.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_seq_length: int = 2048,
        max_prompt_token_length: int | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.max_prompt_token_length = max_prompt_token_length

    def process(self, dataset: Dataset, num_proc: int = 4) -> Dataset:
        """Tokenize and filter the dataset.

        Args:
            dataset: Raw preference dataset with ``chosen`` and ``rejected``
                columns (lists of message dicts).
            num_proc: Number of parallel workers for ``dataset.map``.

        Returns:
            Tokenized dataset with chosen/rejected input IDs, attention masks,
            and labels.
        """
        logger.info("Tokenizing %d preference pairs...", len(dataset))
        tokenized = dataset.map(
            self._tokenize_example,
            num_proc=num_proc,
            remove_columns=dataset.column_names,
            desc="Tokenizing",
        )

        # Filter sequences that exceed the maximum length.
        original_size = len(tokenized)
        tokenized = tokenized.filter(
            lambda ex: (
                len(ex[INPUT_IDS_CHOSEN_KEY]) <= self.max_seq_length
                and len(ex[INPUT_IDS_REJECTED_KEY]) <= self.max_seq_length
            ),
            num_proc=num_proc,
            desc="Filtering by length",
        )
        if self.max_prompt_token_length is not None:
            tokenized = tokenized.filter(
                lambda ex: ex["prompt_length"] <= self.max_prompt_token_length,
                num_proc=num_proc,
                desc="Filtering by prompt length",
            )

        filtered_pct = (1 - len(tokenized) / max(original_size, 1)) * 100
        logger.info(
            "After filtering: %d examples (removed %.1f%%)",
            len(tokenized),
            filtered_pct,
        )

        # Add an index column for reference cache lookups.
        tokenized = tokenized.map(
            lambda _, idx: {"index": idx},
            with_indices=True,
            num_proc=1,
            desc="Adding index",
        )
        return tokenized

    def _tokenize_example(self, example: dict[str, Any]) -> dict[str, Any]:
        """Tokenize a single chosen/rejected example pair."""
        chosen_messages = example["chosen"]
        rejected_messages = example["rejected"]

        # Build the prompt from all messages except the final assistant response.
        prompt_messages = chosen_messages[:-1]

        prompt_ids = self.tokenizer.apply_chat_template(
            prompt_messages, tokenize=True, add_generation_prompt=True
        )
        chosen_ids = self.tokenizer.apply_chat_template(
            chosen_messages, tokenize=True
        )
        rejected_ids = self.tokenizer.apply_chat_template(
            rejected_messages, tokenize=True
        )

        prompt_len = len(prompt_ids)

        # Labels: mask prompt tokens with -100 so only the response is trained.
        chosen_labels = [-100] * prompt_len + chosen_ids[prompt_len:]
        rejected_labels = [-100] * prompt_len + rejected_ids[prompt_len:]

        return {
            INPUT_IDS_CHOSEN_KEY: chosen_ids,
            ATTENTION_MASK_CHOSEN_KEY: [1] * len(chosen_ids),
            LABELS_CHOSEN_KEY: chosen_labels,
            INPUT_IDS_REJECTED_KEY: rejected_ids,
            ATTENTION_MASK_REJECTED_KEY: [1] * len(rejected_ids),
            LABELS_REJECTED_KEY: rejected_labels,
            "prompt_length": prompt_len,
        }
