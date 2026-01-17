import torch
import json
import jsonlines
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import gc
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
import time
import logging

# ==========================================================
# 0. Configuration & Logging
# ==========================================================
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

def get_args():
    parser = argparse.ArgumentParser(description="Cross-Lingual Activation Disparity Probe")
    parser.add_argument("--in_file_path", type=str, required=True, help="Input .jsonl file")
    parser.add_argument("--visualize_path", type=str, required=True, help="Path to save output (PDF/JSON)")
    parser.add_argument("--pretrained_model_path", type=str, required=True, help="Model path")
    parser.add_argument("--model_type", type=str, default="llama3", help="Model type identifier")
    parser.add_argument("--anchor_pair", type=str, default="zh-en", help="The high-resource baseline pair")
    return parser.parse_args()

# ==========================================================
# 1. Activation Collector
# ==========================================================
class ActivationCollector:
    def __init__(self, model, tokenizer, model_type, num_layers, num_neurons, device):
        self.model = model
        self.tokenizer = tokenizer
        self.model_type = model_type
        self.num_layers = num_layers
        self.num_neurons = num_neurons
        self.device = device
        self.reset()

    def reset(self):
        n = self.num_layers
        self.save_flag = False
        self.data_idx = 0
        self.activation_matrix_total = [None] * n
        self.avg_activate = [None] * n

    def find_output_start_idx(self, token_ids):
        # Robust special token handling
        try:
            start_header = self.tokenizer.convert_tokens_to_ids("<|start_header_id|>")
            assistant_id = self.tokenizer.convert_tokens_to_ids("assistant")
            end_header = self.tokenizer.convert_tokens_to_ids("<|end_header_id|>")
        except Exception:
            # Fallback for models without specific special tokens
            return 0

        seq = [start_header, assistant_id, end_header]
        L = len(seq)
        hits = [i for i in range(len(token_ids) - L + 1) if token_ids[i:i + L] == seq]
        return hits[-1] + L if hits else 0

    def mlp_forward_hook(self, layer_idx):
        layer = self.model.model.layers[layer_idx]
        gate_proj = layer.mlp.gate_proj
        up_proj = layer.mlp.up_proj
        down_proj = layer.mlp.down_proj
        act_fn = layer.mlp.act_fn
        original_forward = layer.mlp.forward

        def hooked_forward(x):
            if self.save_flag:
                gate_val = gate_proj(x)
                act = act_fn(gate_val)
                up_val = up_proj(x)
                
                # Calculate sparsity on the output sequence only
                # act shape: [batch, seq, dim]
                if act.shape[1] > self.data_idx:
                    act_segment = act[:, self.data_idx:, :]
                    # Sum over sequence length -> [batch, dim]
                    act_sum = act_segment.sum(dim=1, keepdim=True)
                    # Binary mask: >0 means neuron fired at least once
                    act_bin = (act_sum > 0).squeeze().squeeze()

                    if self.activation_matrix_total[layer_idx] is None:
                        self.activation_matrix_total[layer_idx] = act_bin.clone()
                        self.avg_activate[layer_idx] = act_bin.sum()
                    else:
                        self.activation_matrix_total[layer_idx] |= act_bin
                        self.avg_activate[layer_idx] += act_bin.sum()

                return down_proj(act * up_val)
            return original_forward(x)
        return hooked_forward

    def attach_hooks(self):
        for i in range(self.num_layers):
            self.model.model.layers[i].mlp.forward = self.mlp_forward_hook(i)

    def evaluate_per_example(self, in_file_path):
        self.attach_hooks()
        res_data = []

        with jsonlines.open(in_file_path) as reader:
            all_datas = list(reader)
            
        logger.info(f"Processing {len(all_datas)} samples...")
        
        for data in tqdm(all_datas, desc="Probing"):
            cur_input = data["src"]
            cur_output = data["pred"]
            cur_pair = data["pair_type"]
            
            chat = [
                {'role': 'user', 'content': cur_input},
                {'role': 'assistant', 'content': cur_output},
            ]
            
            self.reset()
            

            chat_str = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            

            chat_ids_list = self.tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
            self.data_idx = self.find_output_start_idx(chat_ids_list)
            
            inputs_dict = self.tokenizer(chat_str, return_tensors='pt')
            
            input_tensor = inputs_dict["input_ids"].to(self.device)
            mask_tensor = inputs_dict["attention_mask"].to(self.device)

            self.save_flag = True
            with torch.inference_mode():
                _ = self.model(input_ids=input_tensor, attention_mask=mask_tensor)
            
            # Normalize
            avg = []
            for a in self.avg_activate:
                val = (a.item() / self.num_neurons) if a is not None else 0.0
                avg.append(val)
            
            data.update({
                'pair_type': cur_pair,
                'activations_avg': {'ww': avg},
            })
            res_data.append(data)
            
        return res_data

# ==========================================================
# 2. Analysis & Export
# ==========================================================
def save_analysis_report(delta_R, anchor_vals, target_vals, target_pair, args, save_path):
    """
    Saves a self-contained JSON report suitable for reproducibility.
    """
    base_name = os.path.splitext(save_path)[0]
    json_path = f"{base_name}.json"
    
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    
    report = {
        "metadata": {
            "model": args.pretrained_model_path,
            "anchor_pair": args.anchor_pair,
            "target_pair": target_pair,
            "timestamp": timestamp,
            "metric": "Activation Ratio (Sparsity)"
        },
        "statistics": {
            "mean_delta": float(np.mean(delta_R)),
            "max_delta": float(np.max(delta_R)),
            "max_delta_layer": int(np.argmax(delta_R))
        },
        "layer_wise_details": []
    }
    
    for i, (d, anc, tgt) in enumerate(zip(delta_R, anchor_vals, target_vals)):
        report["layer_wise_details"].append({
            "layer_idx": i,
            "delta_R": round(d, 6),
            "anchor_val": round(anc, 6),
            "target_val": round(tgt, 6)
        })
        
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=4)
        
    logger.info(f"Analysis report saved to: {json_path}")


def analyze_activation(res_data, num_layers, args):
    # 1. Aggregation
    pair_types = list(set([d['pair_type'] for d in res_data]))
    pair_sums = {p: [0.0] * num_layers for p in pair_types}
    pair_counts = {p: 0 for p in pair_types}

    for d in res_data:
        cur_list = d['activations_avg']['ww']
        p = d['pair_type']
        pair_sums[p] = [a + b for a, b in zip(pair_sums[p], cur_list)]
        pair_counts[p] += 1

    avg_dict = {p: [v / pair_counts[p] for v in pair_sums[p]] for p in pair_types}

    # 2. Comparison Logic
    anchor_pair = args.anchor_pair
    # Find the first pair that isn't the anchor
    target_pair = next((p for p in avg_dict.keys() if p != anchor_pair), None)

    if anchor_pair in avg_dict and target_pair:
        logger.info(f"Comparing: {target_pair} (Target) vs {anchor_pair} (Anchor)")
        
        anchor_vals = avg_dict[anchor_pair]
        target_vals = avg_dict[target_pair]
        
        delta_R = [tgt - anc for tgt, anc in zip(target_vals, anchor_vals)]

        # 3. Save JSON Report
        save_analysis_report(delta_R, anchor_vals, target_vals, target_pair, args, args.visualize_path)

        # 4. Plotting
        # ACL-compliant font settings (Type 42 / TrueType for editability)
        plt.rcParams.update({
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.size": 12
        })
        
        fig_path = os.path.splitext(args.visualize_path)[0] + ".pdf"
        plt.figure(figsize=(10, 5))
        
        plt.bar(range(num_layers), [x * 10 for x in delta_R], 
                color='#6baed6', edgecolor='#2171b5', linewidth=0.8, alpha=0.9)
        
        plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
        
        plt.title(f"Activation Gap: {target_pair} vs {anchor_pair}", fontsize=14)
        plt.xlabel("Layer Index", fontsize=12)
        plt.ylabel(r"$\Delta$ Activation Ratio ($\times 10$)", fontsize=12)
        
        plt.tight_layout()
        plt.grid(axis='y', linestyle='--', alpha=0.3)
        
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        logger.info(f"Visualization saved to: {fig_path}")

    else:
        available = list(avg_dict.keys())
        logger.error(f"Missing required pairs. Anchor: {anchor_pair}, Available: {available}")


# ==========================================================
# Main
# ==========================================================
if __name__ == "__main__":
    args = get_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    logger.info(f"Model: {args.pretrained_model_path}")

    model = AutoModelForCausalLM.from_pretrained(
        args.pretrained_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model_path)

    num_layers = model.config.num_hidden_layers
    num_neurons = model.config.intermediate_size

    collector = ActivationCollector(
        model, tokenizer, args.model_type,
        num_layers, num_neurons, device
    )

    res_data = collector.evaluate_per_example(args.in_file_path)
    analyze_activation(res_data, num_layers, args)
