# DPO Preference Tuning

> Align language models with human preferences using Direct Preference Optimization on chosen/rejected response pairs — no reward model required.

## Overview

### What is this?

This workflow fine-tunes a pre-trained language model so that its outputs align with human preferences. Given pairs of responses where one is preferred ("chosen") over the other ("rejected"), Direct Preference Optimization (DPO) teaches the model to produce responses that better match what humans consider high-quality, helpful, and safe — without needing a separate reward model.

### Why use this?

Traditional RLHF requires training a reward model and then running reinforcement learning, which is computationally expensive and complex to tune. DPO reformulates the preference optimization problem so you can skip the reward model entirely and directly optimize the language model from preference data. This makes preference tuning simpler, more stable, and more accessible.

### When to use this?

Use this workflow when you have:
- A supervised fine-tuned (SFT) language model checkpoint
- A preference dataset with chosen/rejected response pairs
- A goal of improving response quality, helpfulness, or safety

**Example use cases:**
- Post-training alignment as the second stage of an instruction-tuning pipeline (SFT → DPO → RLVR)
- Teaching a model to produce more helpful, detailed, or accurate responses
- Reducing harmful or undesirable model behaviors using preference data
- Reproducing the Tulu 3 DPO training stage from [AllenAI's open-instruct](https://github.com/allenai/open-instruct)

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (24 GB+ VRAM recommended; multi-GPU for larger models)
- [PyTorch](https://pytorch.org/) 2.1+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-allenai-open-instruct-dpo-preference-tuning.git
cd workflow-allenai-open-instruct-dpo-preference-tuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Single GPU — quick test with defaults
python scripts/train.py --config config/default.yaml

# Multi-GPU with Accelerate (8 GPUs)
accelerate launch --num_processes 8 scripts/train.py --config config/default.yaml

# Multi-node with DeepSpeed ZeRO-3
accelerate launch \
    --config_file config/deepspeed/ds_zero3.yaml \
    --num_machines 4 --num_processes 32 \
    scripts/train.py --config config/experiments/tulu3_8b.yaml
```

---

## Project Structure

```
workflow-allenai-open-instruct-dpo-preference-tuning/
├── README.md
├── requirements.txt
├── config/
│   ├── default.yaml                  # Default hyperparameters
│   ├── deepspeed/
│   │   ├── ds_zero2.yaml             # Accelerate + DeepSpeed ZeRO-2
│   │   └── ds_zero3.yaml             # Accelerate + DeepSpeed ZeRO-3
│   └── experiments/
│       └── tulu3_8b.yaml             # Tulu 3 8B reproduction config
├── src/
│   ├── data/
│   │   ├── dataset.py                # Dataset loading and collation
│   │   └── processor.py              # Tokenization and preprocessing
│   ├── models/
│   │   └── loader.py                 # Model and tokenizer loading
│   ├── training/
│   │   ├── losses.py                 # DPO / DPO-norm / SimPO / WPO losses
│   │   ├── reference_cache.py        # Reference logprob caching
│   │   └── trainer.py                # Main training loop
│   └── utils/
│       ├── checkpoint.py             # Saving and Hub upload
│       └── config.py                 # Configuration dataclasses
├── scripts/
│   ├── train.py                      # CLI entry point
│   └── run_dpo.sh                    # Example launch script
└── tests/
    ├── test_config.py                # Config loading tests
    └── test_losses.py                # Loss function tests
```

**Why this structure?** The codebase is organized as a standard ML training project. Configuration is separate from code, allowing experiments to be defined declaratively in YAML. The `src/` package groups code by responsibility — data loading, model management, training logic, and utilities — so each file has a single clear purpose. Entry points live in `scripts/` to keep the library code importable.

---

## Configuration

All hyperparameters are set in YAML config files. CLI arguments override YAML values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_name_or_path` | HuggingFace model ID or local path | `meta-llama/Llama-3.1-8B` |
| `dataset_mixer_list` | Alternating dataset names and proportions | Tulu 3 preference mix |
| `loss_type` | Loss variant: `dpo`, `dpo_norm`, `simpo`, `wpo` | `dpo_norm` |
| `beta` | KL-divergence temperature (higher = more conservative) | `5.0` |
| `learning_rate` | Peak learning rate | `5e-7` |
| `per_device_train_batch_size` | Batch size per GPU | `1` |
| `gradient_accumulation_steps` | Gradient accumulation steps | `16` |
| `num_epochs` | Number of training epochs | `1` |
| `max_seq_length` | Maximum token sequence length | `2048` |
| `use_flash_attn` | Enable Flash Attention 2 | `true` |
| `gradient_checkpointing` | Trade compute for memory | `true` |
| `zero_stage` | DeepSpeed ZeRO stage (2 or 3) | `3` |
| `use_lora` | Use LoRA adapters instead of full fine-tuning | `false` |

### Loss Types

| Loss | Description | Reference Model? |
|------|-------------|:---:|
| `dpo` | Standard DPO (Rafailov et al., 2023) | Yes |
| `dpo_norm` | Length-normalized DPO (default, recommended) | Yes |
| `simpo` | SimPO — reference-free, length-normalized | No |
| `wpo` | Weighted Preference Optimization | Yes |

---

## Detailed Usage

### Step-by-Step Guide

The workflow runs five stages automatically:

1. **Environment Setup** — Accelerate and DeepSpeed handle distributed initialization.
2. **Preference Data Loading** — Loads preference datasets from HuggingFace Hub, tokenizes chosen/rejected pairs, and filters by sequence length.
3. **Reference Logprob Caching** — Computes log-probabilities from the initial (reference) model for the entire dataset, then frees the reference model from GPU memory.
4. **DPO Training** — Trains the policy model using the DPO loss, which maximizes the margin between chosen and rejected responses relative to the reference.
5. **Checkpoint Saving** — Saves the final model (and optionally uploads to HuggingFace Hub).

### Advanced Options

```bash
# Use LoRA for parameter-efficient training
python scripts/train.py --config config/default.yaml \
    --use_lora true --lora_rank 64 --lora_alpha 16

# SimPO (no reference model needed — faster, lower memory)
python scripts/train.py --config config/default.yaml \
    --loss_type simpo --beta 2.0 --gamma_beta_ratio 0.5

# Enable W&B experiment tracking
python scripts/train.py --config config/default.yaml \
    --with_tracking true --wandb_project my-dpo-project

# Push final model to HuggingFace Hub
python scripts/train.py --config config/default.yaml \
    --push_to_hub true --hf_repo_id my-org/my-dpo-model

# Resume from a checkpoint
python scripts/train.py --config config/default.yaml \
    --resume_from_checkpoint output/dpo/step_500
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project follows standard Python conventions. Type hints are used throughout.

---

## References

- [Open Instruct](https://github.com/allenai/open-instruct) — Source implementation by AllenAI
- [Tulu 3 Paper](https://arxiv.org/abs/2411.15124) — Full post-training pipeline description
- [DPO Paper](https://arxiv.org/abs/2305.18290) — Direct Preference Optimization: Your Language Model is Secretly a Reward Model
- [Open Instruct Documentation](https://allenai.github.io/open-instruct/)

---

## License

This project is provided for educational and research purposes. See the [AllenAI Open Instruct repository](https://github.com/allenai/open-instruct) for original license terms.
