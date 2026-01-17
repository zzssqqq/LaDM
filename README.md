# LaDM: Layer-aware Dual-directional Modulation for Low-resource Machine Translation
This repository contains the official PyTorch implementation for the paper "Layer-aware Dual-directional Modulation for Low-resource Machine Translation"

# 📖 Abstract
Although Large Language Models (LLMs) have achieved remarkable success in Machine Translation, a significant performance gap persists between high-resource and low-resource languages. This project introduces LaDM (Layer-aware Dual-directional Modulation), a framework that investigates internal activation mechanisms to bridge this gap.
We propose a metric termed Activation Disparity ($\Delta R$) to quantify the divergence between high and low-resource MT. Based on this, we classify layers into:
- **Task-Adaptive Layers (TAL, \($\Delta R$ > 0 \))**: Encode task-specific signals.
- **Legacy-Inert Layers (LIL, \($\Delta R$ < 0 \))**: Dominated by pre-trained bias.

LaDM introduces learnable latent gating parameters to derive differentiable modulation factors, which adaptively regulate the magnitude of layer outputs. Integrated with Low-Rank Adaptation (LoRA), this mechanism structurally differentiates optimization dynamics. LaDM amplifies Task Alignment Layers (TAL) to consolidate critical features, while inhibiting Legacy Inertia Layers (LIL) to dampen misaligned pre-trained biases.

⚡ Quick Start
1. Installation
pip install torch transformers peft accelerate datasets

2. Data Preparation

Place your parallel corpus data in the data/ directory:

Source file (e.g., train.zh)
Target file (e.g., train.vi)

🚀 Execution Workflow

This framework follows a Two-Step pipeline: Probing → Training

# Generates 'data/delta_R_analysis.json'
bash scripts/run_probing.sh


Output:
A JSON file containing layer-wise sensitivity scores.
This file is required for Step 2.

Step 2: LaDM Training

Start the fine-tuning process. This loads the Base Model, applies LoRA adapters, and injects the LaDM Hooks based on the JSON generated in Step 1.

# Starts the main training loop with Boost/Mute modulation
bash scripts/run_training.sh

⚙️ Configuration

You can customize the hyperparameters inside the scripts:

scripts/run_training.sh Example
accelerate launch train.py \
    --model_path "/path/to/Qwen2.5-7B" \
    --src_file "data/train.zh" \
    --tgt_file "data/train.vi" \
    --deltaR_path "data/delta_R_analysis.json" \
    --output_dir "checkpoints/ladm_output" \
    --modulation_mode "both" \  # Options: positive, negative, both
    --top_k 3 \                 # Number of layers to modulate
    --boost_range "1.03,1.07" \ # Scaling range for Boost
    --mute_range "0.91,0.96" \  # Scaling range for Mute
    --gate_lr 5e-5              # Learning rate for Gate parameters

📊 Artifacts & Logging

After training, check the output_dir for:

adapter_model.bin: The saved LoRA weights

train.log: Detailed logs showing real-time Gate values and Scales

Example log:

Step 100 | loss: 1.23 | sel_idx: [27, 26, 0] | gates: [0.55, 0.48] | scales: [1.04, 1.02]


gate_history.json: A full record of gate evolution for visualization
