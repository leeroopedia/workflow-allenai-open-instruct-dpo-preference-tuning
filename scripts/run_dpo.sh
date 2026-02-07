#!/usr/bin/env bash
# ============================================================================
# DPO Preference Tuning — Example launch script
#
# This script mirrors the Tulu 3 DPO 8B configuration from AllenAI's
# open-instruct repository.  Adjust cluster, node count, and model
# parameters to match your hardware.
#
# Usage:
#   # Single GPU (for testing):
#   bash scripts/run_dpo.sh
#
#   # Multi-GPU with Accelerate:
#   accelerate launch --num_processes 8 scripts/train.py --config config/default.yaml
#
#   # Multi-node with DeepSpeed (4 nodes x 8 GPUs):
#   accelerate launch \
#       --config_file config/deepspeed/ds_zero3.yaml \
#       --num_machines 4 \
#       --num_processes 32 \
#       scripts/train.py --config config/experiments/tulu3_8b.yaml
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

python "$SCRIPT_DIR/train.py" \
    --config "$PROJECT_DIR/config/default.yaml" \
    "$@"
