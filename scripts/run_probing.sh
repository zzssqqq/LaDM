#!/bin/bash

# =========================================================
# Script: Run Activation Probing (Stage 1)
# =========================================================

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$PYTHONPATH:$(pwd)

# 1. Configuration
MODEL_PATH="meta-llama/Meta-Llama-3-8B"
DATA_FILE="data/probe/translate_pairs-zhhin.jsonl"
OUTPUT_DIR="output/analysis_llama3_zhhi"

mkdir -p "$OUTPUT_DIR"

echo "Starting Activation Disparity Calculation..."


python Identify-MT-sensitive-modules/activation_diff_probe.py \
    --pretrained_model_path "$MODEL_PATH" \
    --in_file_path "$DATA_FILE" \
    --visualize_path "$OUTPUT_DIR/delta_R_analysis" \
    --anchor_pair "zh-en" \
    --model_type "llama3"

echo "Analysis Finished!"
echo "   JSON Report: $OUTPUT_DIR/delta_R_analysis.json"
echo "   Plot PDF   : $OUTPUT_DIR/delta_R_analysis.pdf"