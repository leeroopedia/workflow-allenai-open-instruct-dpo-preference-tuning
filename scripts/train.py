#!/usr/bin/env python3
"""
DPO Preference Tuning — Main training entry point.

Trains a language model using Direct Preference Optimization (DPO)
on chosen/rejected response pairs from a preference dataset.

Usage:
    # With a YAML config file:
    python scripts/train.py --config config/default.yaml

    # With command-line overrides:
    python scripts/train.py \
        --model_name_or_path meta-llama/Llama-3.1-8B \
        --dataset_mixer_list allenai/llama-3.1-tulu-3-8b-preference-mixture 1.0 \
        --loss_type dpo_norm \
        --beta 5.0 \
        --output_dir output/dpo

    # With Accelerate for multi-GPU:
    accelerate launch --num_processes 8 scripts/train.py --config config/default.yaml

    # With DeepSpeed:
    accelerate launch --config_file config/deepspeed/ds_zero3.yaml \
        scripts/train.py --config config/default.yaml

    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import PreferenceDataCollator, load_preference_dataset
from src.data.processor import PreferenceDatasetProcessor
from src.models.loader import load_model_for_dpo
from src.training.trainer import DPOTrainer
from src.utils.config import DPOConfig, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> DPOConfig:
    """Parse CLI arguments and return a :class:`DPOConfig`."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Config file — all fields can also be overridden individually.
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to a YAML configuration file.",
    )

    # Model.
    parser.add_argument("--model_name_or_path", type=str)
    parser.add_argument("--model_revision", type=str)
    parser.add_argument("--use_flash_attn", type=lambda x: x.lower() == "true", default=None)
    parser.add_argument("--torch_dtype", type=str)
    parser.add_argument("--gradient_checkpointing", type=lambda x: x.lower() == "true", default=None)

    # Dataset.
    parser.add_argument("--dataset_mixer_list", nargs="+", type=str)
    parser.add_argument("--max_seq_length", type=int)
    parser.add_argument("--max_prompt_token_length", type=int)
    parser.add_argument("--preprocessing_num_workers", type=int)
    parser.add_argument("--chat_template_name", type=str)

    # DPO loss.
    parser.add_argument("--loss_type", type=str, choices=["dpo", "dpo_norm", "simpo", "wpo"])
    parser.add_argument("--beta", type=float)
    parser.add_argument("--gamma_beta_ratio", type=float)
    parser.add_argument("--label_smoothing", type=float)

    # Training schedule.
    parser.add_argument("--num_epochs", type=int)
    parser.add_argument("--per_device_train_batch_size", type=int)
    parser.add_argument("--gradient_accumulation_steps", type=int)
    parser.add_argument("--learning_rate", type=float)
    parser.add_argument("--lr_scheduler_type", type=str)
    parser.add_argument("--warmup_ratio", type=float)
    parser.add_argument("--weight_decay", type=float)
    parser.add_argument("--max_grad_norm", type=float)
    parser.add_argument("--max_train_steps", type=int)
    parser.add_argument("--seed", type=int)

    # LoRA.
    parser.add_argument("--use_lora", type=lambda x: x.lower() == "true", default=None)
    parser.add_argument("--lora_rank", type=int)
    parser.add_argument("--lora_alpha", type=int)
    parser.add_argument("--lora_dropout", type=float)

    # Distributed.
    parser.add_argument("--zero_stage", type=int)

    # Logging.
    parser.add_argument("--logging_steps", type=int)
    parser.add_argument("--with_tracking", type=lambda x: x.lower() == "true", default=None)
    parser.add_argument("--wandb_project", type=str)
    parser.add_argument("--wandb_entity", type=str)
    parser.add_argument("--exp_name", type=str)

    # Checkpointing.
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--checkpointing_steps", type=int)
    parser.add_argument("--keep_last_n_checkpoints", type=int)
    parser.add_argument("--resume_from_checkpoint", type=str)

    # Hub.
    parser.add_argument("--push_to_hub", type=lambda x: x.lower() == "true", default=None)
    parser.add_argument("--hf_repo_id", type=str)
    parser.add_argument("--hf_repo_revision", type=str)

    args = parser.parse_args()

    # Start from YAML config or defaults.
    if args.config:
        config = load_config(args.config)
    else:
        config = DPOConfig()

    # Override with any explicit CLI arguments.
    for key, value in vars(args).items():
        if key == "config" or value is None:
            continue
        setattr(config, key, value)

    return config


def main() -> None:
    config = parse_args()

    logger.info("=" * 60)
    logger.info("DPO Preference Tuning")
    logger.info("=" * 60)
    logger.info("Model: %s", config.model_name_or_path)
    logger.info("Loss type: %s (beta=%.2f)", config.loss_type, config.beta)
    logger.info("Output: %s", config.output_dir)

    # Step 1: Load model and tokenizer.
    logger.info("--- Step 1: Loading model ---")
    model, tokenizer = load_model_for_dpo(config)

    # Step 2: Load and process preference data.
    logger.info("--- Step 2: Loading preference data ---")
    raw_dataset = load_preference_dataset(
        dataset_mixer_list=config.dataset_mixer_list,
        seed=config.seed,
    )
    logger.info("Raw dataset: %d examples", len(raw_dataset))

    processor = PreferenceDatasetProcessor(
        tokenizer=tokenizer,
        max_seq_length=config.max_seq_length,
        max_prompt_token_length=config.max_prompt_token_length,
    )
    processed_dataset = processor.process(
        raw_dataset,
        num_proc=config.preprocessing_num_workers,
    )

    collator = PreferenceDataCollator(
        tokenizer=tokenizer,
        max_seq_length=config.max_seq_length,
    )
    train_dataloader = torch.utils.data.DataLoader(
        processed_dataset,
        batch_size=config.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        drop_last=True,
    )

    # Step 3-5: Train (includes reference caching, training loop, and saving).
    logger.info("--- Step 3-5: Training ---")
    trainer = DPOTrainer(
        config=config,
        model=model,
        tokenizer=tokenizer,
        train_dataloader=train_dataloader,
    )
    trainer.train()

    logger.info("=" * 60)
    logger.info("Done!")
    logger.info("=" * 60)


# We need torch for the DataLoader.
import torch  # noqa: E402

if __name__ == "__main__":
    main()
