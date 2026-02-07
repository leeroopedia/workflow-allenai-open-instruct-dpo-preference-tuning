"""
Model loading utilities for DPO training.

Loads a causal language model from HuggingFace Hub or a local checkpoint,
with optional LoRA adapter injection and flash-attention support.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from src.utils.config import DPOConfig

logger = logging.getLogger(__name__)

# Torch dtype string → torch.dtype mapping.
_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def load_model_for_dpo(
    config: DPOConfig,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load model and tokenizer for DPO training.

    When ``config.use_lora`` is ``True`` the base model is loaded in the
    specified dtype and a LoRA adapter is injected via PEFT.  Flash
    Attention 2 is enabled when ``config.use_flash_attn`` is ``True``.

    Args:
        config: Full DPO configuration.

    Returns:
        A ``(model, tokenizer)`` tuple ready for training.
    """
    torch_dtype = _DTYPE_MAP.get(config.torch_dtype, torch.bfloat16)

    logger.info("Loading model: %s", config.model_name_or_path)

    model_kwargs: dict = {
        "torch_dtype": torch_dtype,
        "low_cpu_mem_usage": config.low_cpu_mem_usage,
    }
    if config.use_flash_attn:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    if config.model_revision:
        model_kwargs["revision"] = config.model_revision

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        **model_kwargs,
    )

    # Enable gradient checkpointing for memory savings.
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        logger.info("Gradient checkpointing enabled")

    # LoRA adapter injection.
    if config.use_lora:
        from peft import LoraConfig, get_peft_model, TaskType

        lora_config = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(model, lora_config)
        logger.info(
            "LoRA adapter injected (rank=%d, alpha=%d)",
            config.lora_rank,
            config.lora_alpha,
        )
        model.print_trainable_parameters()

    # Tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path,
        revision=config.model_revision,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Resize embeddings if the tokenizer has extra tokens.
    if len(tokenizer) > model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))
        logger.info("Resized embeddings to %d", len(tokenizer))

    param_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model loaded: %.1fM parameters (%.1fM trainable)",
        param_count / 1e6,
        trainable_count / 1e6,
    )

    return model, tokenizer
