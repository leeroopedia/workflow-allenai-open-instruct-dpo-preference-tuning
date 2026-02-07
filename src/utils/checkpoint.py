"""
Checkpoint saving and HuggingFace Hub upload utilities.

Handles safe distributed saving of model weights and tokenizer using
Accelerate's state-dict gathering, and optional upload to HuggingFace Hub.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Optional

import torch
from accelerate import Accelerator
from transformers import PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


def save_checkpoint(
    accelerator: Accelerator,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    output_dir: str,
    use_lora: bool = False,
    chat_template_name: str = "tulu",
) -> None:
    """Save model and tokenizer to *output_dir*.

    When running in a distributed setting only the main process writes to
    disk.  For LoRA models the adapter weights are saved separately.

    Args:
        accelerator: Accelerate ``Accelerator`` managing distributed state.
        model: The trained model (may be wrapped by Accelerate / DeepSpeed).
        tokenizer: The tokenizer to save alongside the model.
        output_dir: Directory to write the checkpoint into.
        use_lora: If ``True``, save only the LoRA adapter weights.
        chat_template_name: Chat template identifier stored in the tokenizer
            config for downstream inference.
    """
    accelerator.wait_for_everyone()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    unwrapped = accelerator.unwrap_model(model)

    if use_lora:
        # Save LoRA adapter weights only.
        if accelerator.is_main_process:
            unwrapped.save_pretrained(str(output_dir))
            tokenizer.save_pretrained(str(output_dir))
            logger.info("Saved LoRA adapter to %s", output_dir)
    else:
        # Full-model save via Accelerate (handles DeepSpeed ZeRO-3 gathering).
        state_dict = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            unwrapped.save_pretrained(
                str(output_dir),
                is_main_process=True,
                state_dict=state_dict,
                save_function=accelerator.save,
                safe_serialization=True,
            )
            tokenizer.save_pretrained(str(output_dir))
            logger.info("Saved full model checkpoint to %s", output_dir)

    accelerator.wait_for_everyone()


def push_to_hub(
    folder_path: str,
    hf_repo_id: str,
    hf_repo_revision: Optional[str] = None,
) -> None:
    """Upload a local checkpoint folder to HuggingFace Hub.

    Args:
        folder_path: Path to the local directory containing model artefacts.
        hf_repo_id: HuggingFace Hub repository ID (``org/name`` or ``name``).
        hf_repo_revision: Optional branch/revision to push to.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=hf_repo_id, exist_ok=True)

    kwargs: dict = {"folder_path": folder_path, "repo_id": hf_repo_id}
    if hf_repo_revision:
        kwargs["revision"] = hf_repo_revision

    api.upload_folder(**kwargs)
    logger.info("Pushed checkpoint to https://huggingface.co/%s", hf_repo_id)


def cleanup_old_checkpoints(
    output_dir: str,
    keep_last_n: int,
    prefix: str = "step_",
) -> None:
    """Remove old checkpoints, keeping only the most recent *keep_last_n*.

    Args:
        output_dir: Root output directory containing ``step_*`` subdirectories.
        keep_last_n: Number of most-recent checkpoints to retain.
        prefix: Directory name prefix that identifies checkpoint folders.
    """
    output_path = Path(output_dir)
    checkpoint_dirs = sorted(
        [d for d in output_path.iterdir() if d.is_dir() and d.name.startswith(prefix)],
        key=lambda d: int(d.name.replace(prefix, "")),
    )
    for old_dir in checkpoint_dirs[:-keep_last_n]:
        logger.info("Removing old checkpoint: %s", old_dir)
        shutil.rmtree(old_dir)
