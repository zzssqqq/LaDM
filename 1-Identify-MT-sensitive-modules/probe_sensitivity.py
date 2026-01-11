import argparse
import json
import torch
import numpy as np
import os
import logging
import sys
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Configure professional logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
    level=logging.INFO
)
logger = logging.getLogger(__name__)

class VarianceProbe:
    """
    Calculates Accumulated Activation Intensity and Cross-Layer Variance.
    """
    def __init__(self, model, tokenizer, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        self.num_layers = model.config.num_hidden_layers
        self.hidden_size = model.config.hidden_size
        self.intermediate_size = model.config.intermediate_size
        
        # Target modules m in {MLP, Q, K, V, O}
        self.target_modules = ["mlp", "q_proj", "k_proj", "v_proj", "o_proj"]
        
        # Buffer: {module_type: Tensor(shape=[num_layers])}
        # Stores the sum of intensity ratios across the dataset.
        self.accumulated_sum = defaultdict(lambda: torch.zeros(self.num_layers, device=device, dtype=torch.float64))
        
        self.total_samples = 0
        self.hooks = []
        self._current_prompt_offset = 0

    def _get_activation_hook(self, layer_idx: int, module_type: str):
        """
        Computes the activation intensity for a single forward pass.
        Implements the indicator function I(h > 0).
        """
        def hook_fn(module, input, output):
            # LLaMA attention outputs are tuples; extract hidden states
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output

            # Exclude prompt tokens to focus on generation
            # shape: (batch_size, seq_len, hidden_dim)
            if hidden_states.shape[1] <= self._current_prompt_offset:
                return
            
            gen_states = hidden_states[:, self._current_prompt_offset:, :]
            
            # Equation (1): Count positive neurons
            # We sum over the sequence length T immediately here.
            # Normalization by dimension d_dim is performed during aggregation.
            positive_mask = (gen_states > 0).float()
            
            # Sum over (Batch, Time, Dim)
            # We treat the batch as individual samples for mean calculation
            total_active_sum = positive_mask.sum()
            
            # Accumulate raw positive counts
            self.accumulated_sum[module_type][layer_idx] += total_active_sum
            
        return hook_fn

    def register_hooks(self):
        """
        Attaches forward hooks to specific sub-modules.
        """
        self.hooks = []
        logger.info(f"Registering hooks for modules: {self.target_modules}")

        for i, layer in enumerate(self.model.model.layers):
            # 1. MLP: Hook the activation function (SiLU) output
            # This captures the neuron activation state internal to the MLP block.
            h_mlp = layer.mlp.act_fn.register_forward_hook(
                self._get_activation_hook(i, "mlp")
            )
            self.hooks.append(h_mlp)

            # 2. Attention: Hook Q, K, V, O projections
            for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                if hasattr(layer.self_attn, name):
                    module = getattr(layer.self_attn, name)
                    h_attn = module.register_forward_hook(
                        self._get_activation_hook(i, name)
                    )
                    self.hooks.append(h_attn)

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def compute_statistics(self) -> Dict:
        """
        Calculates Expectation E[...] and Variance sigma^2 (Eq. 2).
        Returns a dictionary of statistics sorted by variance.
        """
        results = {}
        ranking_data = []

        # Dimension mapping for normalization
        dim_map = {
            "mlp": self.intermediate_size,
            "q_proj": self.hidden_size, 
            "k_proj": self.hidden_size,
            "v_proj": self.hidden_size,
            "o_proj": self.hidden_size
        }

        for mod in self.target_modules:
            # Retrieve accumulated raw counts (Sum over N samples, T steps, D neurons)
            total_counts = self.accumulated_sum[mod].cpu().numpy()
            
            # Calculate Mean Accumulated Activation Intensity (E[I_m^l])
            # Note: We normalize by (N * D). The summation over T remains in the numerator,
            # representing "Accumulated" intensity over the sequence as per Figure 2.
            # Denominator: total_samples * dimension_size
            denominator = self.total_samples * dim_map.get(mod, self.hidden_size)
            if denominator == 0:
                logger.warning(f"Denominator is 0 for module {mod}")
                continue
                
            expected_intensity_per_layer = total_counts / denominator

            # Calculate Cross-Layer Variance (Equation 2)
            # sigma^2 = (1/L) * Sum( (E[I] - GlobalMean)^2 )
            cross_layer_variance = np.var(expected_intensity_per_layer)
            global_mean = np.mean(expected_intensity_per_layer)

            stat_entry = {
                "module": mod,
                "cross_layer_variance": float(cross_layer_variance),
                "global_mean_intensity": float(global_mean),
                "layer_values": expected_intensity_per_layer.tolist()
            }
            results[mod] = stat_entry
            ranking_data.append(stat_entry)

        # Sort by Variance (Descending) to identify MT-Sensitive modules (Eq. 3)
        ranking_data.sort(key=lambda x: x["cross_layer_variance"], reverse=True)
        
        return {
            "details": results,
            "ranking": ranking_data
        }

def process_dataset(args):
    # Initialization
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Loading model: {args.model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )

    probe = VarianceProbe(model, tokenizer, device)
    probe.register_hooks()

    # Load Data
    data = []
    with open(args.data_path, 'r', encoding='utf-8') as f:
        import jsonlines
        with jsonlines.open(args.data_path) as reader:
            for obj in reader:
                data.append(obj)
    
    if args.max_samples:
        data = data[:args.max_samples]

    logger.info(f"Processing {len(data)} samples...")
    
    probe.total_samples = 0
    
    # Inference Loop
    try:
        for entry in tqdm(data, desc="Calculating Activations"):
            src = entry.get("src", "")
            # We probe the activations during the generation of the prediction/reference
            tgt = entry.get("pred", "") 
            
            if not src or not tgt:
                continue

            # Construct input
            # Assuming standard instruction format or raw concatenation depending on model
            if hasattr(tokenizer, "apply_chat_template"):
                prompt_str = tokenizer.apply_chat_template(
                    [{"role": "user", "content": src}], 
                    tokenize=False, 
                    add_generation_prompt=True
                )
                full_text = prompt_str + tgt
            else:
                prompt_str = f"{src}\n"
                full_text = f"{prompt_str}{tgt}"

            inputs = tokenizer(full_text, return_tensors="pt").to(device)
            prompt_len = tokenizer(prompt_str, return_tensors="pt")["input_ids"].shape[1]
            
            probe._current_prompt_offset = prompt_len
            
            with torch.inference_mode():
                model(**inputs)
            
            probe.total_samples += 1

    finally:
        probe.remove_hooks()

    # Statistical Analysis
    stats = probe.compute_statistics()
    
    # Output Results
    logger.info("="*50)
    logger.info("="*50)
    logger.info(f"{'Rank':<5} {'Module':<10} {'Variance (sigma^2)':<20} {'Mean Intensity':<15}")
    logger.info("-" * 50)
    
    for idx, item in enumerate(stats["ranking"]):
        logger.info(f"{idx+1:<5} {item['module'].upper():<10} {item['cross_layer_variance']:<20.5f} {item['global_mean_intensity']:<15.4f}")
    
    most_sensitive = stats["ranking"][0]["module"]
    logger.info("-" * 50)
    logger.info(f"Identified Most Sensitive Module (m_hat): {most_sensitive.upper()}")
    
    # Save to file
    os.makedirs(args.output_dir, exist_ok=True)
    output_file = os.path.join(args.output_dir, "sensitivity_variance_report.json")
    with open(output_file, 'w') as f:
        json.dump(stats, f, indent=4)
    logger.info(f"Full statistics saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate Layer-wise Activation Variance for MT")
    parser.add_argument("--data_path", type=str, required=True, help="Path to jsonl data file")
    parser.add_argument("--model_path", type=str, required=True, help="HuggingFace model path")
    parser.add_argument("--output_dir", type=str, default="results", help="Output directory")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit number of samples for debugging")
    
    args = parser.parse_args()
    process_dataset(args)