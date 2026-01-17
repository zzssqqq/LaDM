#!/bin/bash

# ==============================================================================
# Script: LaDM Fine-tuning (Stage 2)
# Purpose: using Layer-aware Dual-directional Modulation
# ==============================================================================

# 1. Environment Configuration
# ------------------------------------------------------------------------------
export CUDA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=8

export PYTHONPATH=$PYTHONPATH:LaDM/train

# 2. Core Path Configuration
# ------------------------------------------------------------------------------
MODEL_PATH="meta-llama/Meta-Llama-3-8B"

OUTPUT_ROOT="checkpoints/ladm_Llama_zh_vi"

SRC_FILE="data/zh-vi/trainzh.txt"
TGT_FILE="data/zh-vi/trainvi.txt"
TGT_LANG="Vietnamese"

DELTA_R_PATH="output/analysis_llama_zh-vi/delta_R_analysis.json"

# 3. LaDM Hyperparameters (Paper Settings)
# ------------------------------------------------------------------------------
TOP_K=3                     # Modulate top K layers
BOOST_RANGE="1.03,1.07"     # Amplification range
MUTE_RANGE="0.91,0.96"      # Suppression range
MODE="both"                 # Mode (positive, negative, or both)
GATE_LR="1e-4"              # Gate learning rate

# 4. Training Parameters
# ------------------------------------------------------------------------------
NUM_EPOCHS=4
BATCH_SIZE=4
LORA_LR="5e-5"
# GRAD_ACCUM=4              # Comment out if VRAM is sufficient, enable if insufficient

# 5. Training
# ------------------------------------------------------------------------------
echo "====================================================="
echo "  [Stage 2] Starting LaDM Training"
echo "   Model    : $MODEL_PATH"
echo "   Src File : $SRC_FILE"
echo "   Tgt File : $TGT_FILE"
echo "   Delta R  : $DELTA_R_PATH"
echo "====================================================="

# Check if files exist
if [ ! -f "$TGT_FILE" ]; then
    echo "  Error: Target file '$TGT_FILE' not found!"
    exit 1
fi

python train/train.py \
    --model_path "$MODEL_PATH" \
    --src_file "$SRC_FILE" \
    --tgt_file "$TGT_FILE" \
    --deltaR_path "$DELTA_R_PATH" \
    --output_dir "$OUTPUT_ROOT" \
    --tgt_lang "$TGT_LANG" \
    --num_train_epochs $NUM_EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr "$LORA_LR" \
    --gate_lr "$GATE_LR" \
    --top_k "$TOP_K" \
    --boost_range "$BOOST_RANGE" \
    --mute_range "$MUTE_RANGE" \
    --modulation_mode "$MODE" \
    --gate_l2 0.01 \
    --seed 42

echo "====================================================="
echo " Training Finished!"
echo "   Model saved to: $OUTPUT_ROOT"
echo "====================================================="