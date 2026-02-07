"""
DPO Trainer — main training loop.

Orchestrates the full DPO training pipeline: reference logprob caching,
the training loop with gradient accumulation and mixed-precision, metric
logging, and periodic checkpointing.
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Optional

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizer, get_scheduler

from src.training.losses import compute_loss
from src.training.reference_cache import (
    TensorCache,
    build_reference_logprobs_cache,
    _compute_logprobs,
)
from src.utils.checkpoint import cleanup_old_checkpoints, save_checkpoint
from src.utils.config import DPOConfig, DPOLossType

logger = logging.getLogger(__name__)


def _build_deepspeed_config(
    zero_stage: int = 3,
    offload_optimizer: bool = False,
    offload_param: bool = False,
) -> dict:
    """Build a DeepSpeed ZeRO configuration dictionary.

    Args:
        zero_stage: ZeRO optimization stage (2 or 3).
        offload_optimizer: Offload optimizer states to CPU.
        offload_param: Offload parameters to CPU (stage 3 only).

    Returns:
        DeepSpeed configuration dictionary.
    """
    ds_config: dict = {
        "bf16": {"enabled": "auto"},
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": "auto",
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "zero_optimization": {
            "stage": zero_stage,
            "overlap_comm": True,
            "contiguous_gradients": True,
            "reduce_bucket_size": "auto",
        },
    }

    if zero_stage == 3:
        ds_config["zero_optimization"].update({
            "stage3_prefetch_bucket_size": "auto",
            "stage3_param_persistence_threshold": "auto",
            "stage3_max_live_parameters": 1e9,
            "stage3_max_reuse_distance": 1e9,
            "stage3_gather_16bit_weights_on_model_save": True,
        })

    if offload_optimizer:
        ds_config["zero_optimization"]["offload_optimizer"] = {
            "device": "cpu",
            "pin_memory": True,
        }
    if offload_param and zero_stage == 3:
        ds_config["zero_optimization"]["offload_param"] = {
            "device": "cpu",
            "pin_memory": True,
        }

    return ds_config


def _forward_pass(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    average_log_prob: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a forward pass and return chosen/rejected log-probs.

    Performs two separate forward passes for chosen and rejected to
    minimize peak memory usage.

    Args:
        model: The policy model.
        batch: Collated preference batch.
        average_log_prob: Whether to average per-token log-probs.

    Returns:
        ``(chosen_logps, rejected_logps)``.
    """
    chosen_out = model(
        input_ids=batch["chosen_input_ids"],
        attention_mask=batch["chosen_attention_mask"],
    )
    chosen_logps = _compute_logprobs(
        chosen_out.logits, batch["chosen_labels"], average_log_prob
    )

    rejected_out = model(
        input_ids=batch["rejected_input_ids"],
        attention_mask=batch["rejected_attention_mask"],
    )
    rejected_logps = _compute_logprobs(
        rejected_out.logits, batch["rejected_labels"], average_log_prob
    )

    return chosen_logps, rejected_logps


class DPOTrainer:
    """Orchestrates DPO preference tuning.

    Example::

        trainer = DPOTrainer(config, model, tokenizer, train_dataloader)
        trainer.train()

    Args:
        config: Full DPO configuration.
        model: The policy model to train.
        tokenizer: Tokenizer (needed for checkpointing).
        train_dataloader: DataLoader over the tokenized preference dataset.
    """

    def __init__(
        self,
        config: DPOConfig,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        train_dataloader: DataLoader,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer

        # Accelerate setup.
        ds_config = _build_deepspeed_config(
            zero_stage=config.zero_stage,
            offload_optimizer=config.offload_optimizer,
            offload_param=config.offload_param,
        )

        self.accelerator = Accelerator(
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            log_with=config.report_to if config.with_tracking else None,
            deepspeed_plugin=None,  # Will be picked up from env / CLI
        )
        set_seed(config.seed)

        # Optimizer — separate weight-decay groups.
        no_decay = {"bias", "layer_norm.weight", "LayerNorm.weight"}
        param_groups = [
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if p.requires_grad and not any(nd in n for nd in no_decay)
                ],
                "weight_decay": config.weight_decay,
            },
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if p.requires_grad and any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=config.learning_rate)

        # Determine total training steps.
        num_update_steps_per_epoch = math.ceil(
            len(train_dataloader) / config.gradient_accumulation_steps
        )
        if config.max_train_steps:
            self.max_steps = config.max_train_steps
        else:
            self.max_steps = num_update_steps_per_epoch * config.num_epochs

        scheduler = get_scheduler(
            name=config.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=int(self.max_steps * config.warmup_ratio),
            num_training_steps=self.max_steps,
        )

        # Prepare with Accelerate.
        self.model, self.optimizer, self.train_dataloader, self.scheduler = (
            self.accelerator.prepare(model, optimizer, train_dataloader, scheduler)
        )

        self.reference_cache: Optional[TensorCache] = None
        self.global_step = 0

    def _cache_reference_logprobs(self) -> None:
        """Pre-compute and cache reference model log-probabilities."""
        loss_type = DPOLossType(self.config.loss_type)
        if not loss_type.needs_reference_model:
            logger.info(
                "Loss type '%s' does not require reference logprobs; skipping cache.",
                self.config.loss_type,
            )
            return

        cache_dir = os.path.join(self.config.output_dir, "reference_cache")
        cache_path = os.path.join(cache_dir, "ref_logprobs.pt")

        self.reference_cache = build_reference_logprobs_cache(
            model=self.model,
            dataloader=self.train_dataloader,
            dataset_size=len(self.train_dataloader.dataset),
            device=self.accelerator.device,
            average_log_prob=loss_type.is_average_loss,
            cache_path=cache_path,
        )
        logger.info("Reference logprob cache ready")

    def train(self) -> None:
        """Run the full DPO training loop."""
        config = self.config
        accelerator = self.accelerator
        loss_type_enum = DPOLossType(config.loss_type)

        # Step 1: Cache reference logprobs.
        self._cache_reference_logprobs()

        # Step 2: Initialize tracking.
        if config.with_tracking and accelerator.is_main_process:
            accelerator.init_trackers(
                project_name=config.wandb_project,
                config=vars(config),
            )

        logger.info("Starting DPO training for %d steps", self.max_steps)
        logger.info("  Loss type: %s  |  beta: %.2f", config.loss_type, config.beta)
        logger.info("  Batch size: %d  |  Grad accum: %d", config.per_device_train_batch_size, config.gradient_accumulation_steps)
        logger.info("  Learning rate: %s  |  Scheduler: %s", config.learning_rate, config.lr_scheduler_type)

        self.model.train()
        total_loss = 0.0
        total_chosen_reward = 0.0
        total_rejected_reward = 0.0
        log_steps = 0

        for epoch in range(config.num_epochs):
            logger.info("=== Epoch %d/%d ===", epoch + 1, config.num_epochs)

            for step, batch in enumerate(self.train_dataloader):
                with accelerator.accumulate(self.model):
                    # Forward pass.
                    chosen_logps, rejected_logps = _forward_pass(
                        self.model,
                        batch,
                        average_log_prob=loss_type_enum.is_average_loss,
                    )

                    # Loss computation.
                    losses, chosen_rewards, rejected_rewards = compute_loss(
                        loss_type=config.loss_type,
                        beta=config.beta,
                        policy_chosen_logps=chosen_logps,
                        policy_rejected_logps=rejected_logps,
                        reference_cache=self.reference_cache,
                        batch=batch,
                        gamma_beta_ratio=config.gamma_beta_ratio,
                        label_smoothing=config.label_smoothing,
                    )
                    loss = losses.mean()

                    # Backward.
                    accelerator.backward(loss)

                    if config.max_grad_norm > 0:
                        accelerator.clip_grad_norm_(
                            self.model.parameters(), config.max_grad_norm
                        )

                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()

                # Accumulate metrics.
                total_loss += loss.detach().item()
                total_chosen_reward += chosen_rewards.mean().item()
                total_rejected_reward += rejected_rewards.mean().item()
                log_steps += 1
                self.global_step += 1

                # Logging.
                if self.global_step % config.logging_steps == 0:
                    avg_loss = total_loss / log_steps
                    avg_chosen = total_chosen_reward / log_steps
                    avg_rejected = total_rejected_reward / log_steps
                    accuracy = (chosen_rewards > rejected_rewards).float().mean().item()

                    metrics = {
                        "train/loss": avg_loss,
                        "train/chosen_reward": avg_chosen,
                        "train/rejected_reward": avg_rejected,
                        "train/reward_margin": avg_chosen - avg_rejected,
                        "train/accuracy": accuracy,
                        "train/learning_rate": self.scheduler.get_last_lr()[0],
                        "train/epoch": epoch + step / len(self.train_dataloader),
                        "train/global_step": self.global_step,
                    }
                    if config.with_tracking:
                        accelerator.log(metrics, step=self.global_step)

                    logger.info(
                        "Step %d | loss=%.4f | margin=%.4f | acc=%.3f | lr=%.2e",
                        self.global_step,
                        avg_loss,
                        avg_chosen - avg_rejected,
                        accuracy,
                        self.scheduler.get_last_lr()[0],
                    )
                    total_loss = 0.0
                    total_chosen_reward = 0.0
                    total_rejected_reward = 0.0
                    log_steps = 0

                # Checkpointing.
                if (
                    config.checkpointing_steps
                    and self.global_step % config.checkpointing_steps == 0
                ):
                    ckpt_dir = os.path.join(
                        config.output_dir, f"step_{self.global_step}"
                    )
                    save_checkpoint(
                        accelerator,
                        self.model,
                        self.tokenizer,
                        ckpt_dir,
                        use_lora=config.use_lora,
                        chat_template_name=config.chat_template_name,
                    )
                    if config.keep_last_n_checkpoints:
                        cleanup_old_checkpoints(
                            config.output_dir, config.keep_last_n_checkpoints
                        )

                if self.global_step >= self.max_steps:
                    break

            if self.global_step >= self.max_steps:
                break

        # Final save.
        logger.info("Training complete. Saving final model...")
        save_checkpoint(
            accelerator,
            self.model,
            self.tokenizer,
            config.output_dir,
            use_lora=config.use_lora,
            chat_template_name=config.chat_template_name,
        )

        # Optional HuggingFace Hub upload.
        if config.push_to_hub and config.hf_repo_id and accelerator.is_main_process:
            from src.utils.checkpoint import push_to_hub

            push_to_hub(
                config.output_dir,
                config.hf_repo_id,
                config.hf_repo_revision,
            )

        if config.with_tracking:
            accelerator.end_training()

        logger.info("DPO training finished. Output: %s", config.output_dir)
