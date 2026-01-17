import torch
import torch.nn as nn
import json
import logging
from typing import Tuple, List

class DualAdaptiveLanguageModulation(nn.Module):
    """
    Bidirectional Learnable Language Modulation (Hook Injection Version):
    Directly replaces mlp.forward of internal model layers without changing the external model structure.
    """
    def __init__(
        self,
        model,
        deltaR_path: str,
        top_k: int = 3,
        init_gate_logit_pos: float = -0.3,
        init_gate_logit_neg: float = -1.0,
        boost_range: Tuple[float, float] = (1.03, 1.07),
        mute_range: Tuple[float, float] = (0.91, 0.96),
        modulation_mode: str = "both",
    ):
        super().__init__()
        self.model = model
        self.boost_range = boost_range
        self.mute_range = mute_range
        self.modulation_mode = modulation_mode.lower().strip()
        

        with open(deltaR_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        
        delta_R = []
        
        # Case 1: Your JSON format (contains layer_wise_details)
        if isinstance(raw_data, dict) and "layer_wise_details" in raw_data:
            details = raw_data["layer_wise_details"]
            # Ensure sorting by layer_idx
            details.sort(key=lambda x: x["layer_idx"])
            # Extract delta_R values
            delta_R = [float(item["delta_R"]) for item in details]
            logging.info(f"Loaded {len(delta_R)} layers from 'layer_wise_details'")

        # Case 2: Simple dictionary format {"0": 0.5, "1": -0.2}
        elif isinstance(raw_data, dict):
            try:
                # Try to convert keys to int and sort
                sorted_keys = sorted(raw_data.keys(), key=lambda x: int(x))
                delta_R = [float(raw_data[k]) for k in sorted_keys]
            except ValueError:
                # Fallback: If keys are not numbers, this might not be the dict we are looking for
                logging.error(f"JSON format error: keys are not integers and no 'layer_wise_details' found.")
                raise ValueError("Invalid JSON format for Delta R")

        # Case 3: Simple list format [0.5, -0.2, ...]
        elif isinstance(raw_data, list):
            delta_R = [float(x) for x in raw_data]
            
        else:
            raise ValueError(f"Unsupported DeltaR JSON structure: {type(raw_data)}")

        self.delta_R = delta_R
        num_layers = len(delta_R)
        
        # ======================================================

        # Classify layer indices
        pos_layers = [i for i, v in enumerate(delta_R) if v > 0]
        neg_layers = [i for i, v in enumerate(delta_R) if v < 0]

        pos_top = sorted(pos_layers, key=lambda i: delta_R[i], reverse=True)[:top_k]
        neg_top = sorted(neg_layers, key=lambda i: delta_R[i])[:top_k]

        if self.modulation_mode == "positive":
            selected_idx = list(dict.fromkeys(pos_top))
        elif self.modulation_mode == "negative":
            selected_idx = list(dict.fromkeys(neg_top))
        else:  # both
            selected_idx = list(dict.fromkeys(pos_top + neg_top))

        # Initialize trainable gates
        gate_list = []
        for i in range(num_layers):
            if i in selected_idx:
                if delta_R[i] > 0:
                    p = nn.Parameter(torch.tensor(init_gate_logit_pos))
                else:
                    p = nn.Parameter(torch.tensor(init_gate_logit_neg))
            else:
                p = nn.Parameter(torch.tensor(-20.0), requires_grad=False)
            gate_list.append(p)
        self.language_mod_gate_logits = nn.ParameterList(gate_list)

        # Record selected layers
        self.selected_idx = selected_idx
        self.pos_top = pos_top
        self.neg_top = neg_top

        # Buffer for recording scale
        self._layer_scale_buffers = {}

        # ======================================================
        # Core Hook Injection Logic
        # ======================================================
        for idx in selected_idx:
            orig_forward = self.model.model.layers[idx].mlp.forward
            delta_val = delta_R[idx]

            # Closure function
            def make_modulated_forward(orig_forward, layer_idx, delta_val):
                def modulated_forward(x):
                    gate_logit = self.language_mod_gate_logits[layer_idx]
                    g = torch.sigmoid(gate_logit)
                    
                    if delta_val > 0 and self.modulation_mode in ["positive", "both"]:
                        lo, hi = self.boost_range
                        scale = lo + (hi - lo) * g
                    elif delta_val < 0 and self.modulation_mode in ["negative", "both"]:
                        lo, hi = self.mute_range
                        scale = hi - (hi - lo) * g
                    else:
                        scale = torch.tensor(1.0, dtype=x.dtype, device=x.device)
                    
                    # Save the latest scale (only for log sampling)
                    self._layer_scale_buffers[layer_idx] = float(scale.detach().cpu())
                    return orig_forward(x) * scale
                return modulated_forward

            self.model.model.layers[idx].mlp.forward = make_modulated_forward(
                orig_forward, idx, delta_val
            )

        logging.info(f"LaDM Hook Applied. Selected layers: {selected_idx}")

    def forward(self, *args, **kwargs):
        # Directly call the internal model because forward has been modified by the Hook
        return self.model(*args, **kwargs)

    def get_model(self):
        return self.model

    @torch.no_grad()
    def snapshot_gates_and_scales(self):
        gates = [None] * len(self.language_mod_gate_logits)
        scales = [None] * len(self.language_mod_gate_logits)
        for i, p in enumerate(self.language_mod_gate_logits):
            if p.requires_grad:
                g = torch.sigmoid(p).item()
                gates[i] = g
                scales[i] = self._layer_scale_buffers.get(i, None)
        return gates, scales
