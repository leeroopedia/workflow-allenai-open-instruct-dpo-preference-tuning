"""
Configuration dataclasses for DPO preference tuning.

Defines all hyperparameters and settings for the DPO training pipeline,
including loss type, training schedule, dataset mixing, LoRA, and logging.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import yaml


class DPOLossType(str, Enum):
    """Supported DPO loss variants.

    - ``dpo``: Standard DPO loss from Rafailov et al. (2023).
    - ``dpo_norm``: Length-normalized DPO (SimPO-style normalization).
    - ``simpo``: SimPO loss — reference-free, length-normalized.
    - ``wpo``: Weighted Preference Optimization.
    """

    dpo = "dpo"
    dpo_norm = "dpo_norm"
    simpo = "simpo"
    wpo = "wpo"

    @property
    def is_average_loss(self) -> bool:
        """Whether this loss type uses average (length-normalized) log-probs."""
        return self in (DPOLossType.simpo, DPOLossType.dpo_norm)

    @property
    def needs_reference_model(self) -> bool:
        """Whether this loss type requires cached reference log-probs."""
        return self in (DPOLossType.dpo, DPOLossType.dpo_norm, DPOLossType.wpo)


@dataclass
class DPOConfig:
    """Full configuration for a DPO training run.

    Attributes are grouped by concern: model, data, DPO-specific
    hyperparameters, training schedule, LoRA, distributed training, logging,
    and checkpointing.
    """

    # -- Model -----------------------------------------------------------------
    model_name_or_path: str = "meta-llama/Llama-3.1-8B"
    model_revision: Optional[str] = None
    use_flash_attn: bool = True
    torch_dtype: str = "bfloat16"
    low_cpu_mem_usage: bool = True
    gradient_checkpointing: bool = False

    # -- Dataset ---------------------------------------------------------------
    dataset_mixer_list: list[str] = field(default_factory=lambda: [
        "allenai/llama-3.1-tulu-3-8b-preference-mixture", "1.0",
    ])
    max_seq_length: int = 2048
    max_prompt_token_length: Optional[int] = None
    preprocessing_num_workers: int = 4
    chat_template_name: str = "tulu"

    # -- DPO loss --------------------------------------------------------------
    loss_type: str = "dpo_norm"
    beta: float = 5.0
    gamma_beta_ratio: float = 0.5
    label_smoothing: float = 0.0

    # -- Training schedule -----------------------------------------------------
    num_epochs: int = 1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 5e-7
    lr_scheduler_type: str = "linear"
    warmup_ratio: float = 0.1
    weight_decay: float = 0.0
    max_grad_norm: float = -1.0
    max_train_steps: Optional[int] = None
    seed: int = 42

    # -- LoRA ------------------------------------------------------------------
    use_lora: bool = False
    lora_rank: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.1

    # -- Distributed -----------------------------------------------------------
    zero_stage: int = 3
    offload_optimizer: bool = False
    offload_param: bool = False
    timeout: int = 1800

    # -- Logging ---------------------------------------------------------------
    logging_steps: int = 1
    with_tracking: bool = True
    wandb_project: str = "dpo-preference-tuning"
    wandb_entity: Optional[str] = None
    report_to: str = "wandb"
    exp_name: str = "dpo_run"

    # -- Checkpointing ---------------------------------------------------------
    output_dir: str = "output/dpo"
    checkpointing_steps: Optional[int] = None
    keep_last_n_checkpoints: Optional[int] = None
    resume_from_checkpoint: Optional[str] = None

    # -- Hub -------------------------------------------------------------------
    push_to_hub: bool = False
    hf_repo_id: Optional[str] = None
    hf_repo_revision: Optional[str] = None

    @property
    def dpo_loss_type(self) -> DPOLossType:
        return DPOLossType(self.loss_type)

    @property
    def effective_batch_size(self) -> int:
        """Per-device batch size * gradient accumulation (before multi-GPU)."""
        return self.per_device_train_batch_size * self.gradient_accumulation_steps


def load_config(path: str) -> DPOConfig:
    """Load a :class:`DPOConfig` from a YAML file.

    Args:
        path: Filesystem path to a YAML configuration file.

    Returns:
        A populated ``DPOConfig`` instance.  Keys in the YAML that do not
        correspond to ``DPOConfig`` fields are silently ignored.
    """
    with open(path) as f:
        raw = yaml.safe_load(f)
    known_fields = {fld.name for fld in DPOConfig.__dataclass_fields__.values()}
    filtered = {k: v for k, v in raw.items() if k in known_fields}
    return DPOConfig(**filtered)
