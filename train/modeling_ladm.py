# modeling_ladm.py
import torch
import json
import logging
from typing import Tuple, List

class DualAdaptiveLanguageModulation(torch.nn.Module):
    """
    Implements Layer-aware Dual-directional Modulation (LaDM).
    
    Mechanism:
      - Amplifies layers where Delta R > 0 (Task-Adaptive Layers).
      - Inhibits layers where Delta R < 0 (Legacy-Inert Layers).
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
        
        # Load Layer-wise Delta R statistics
        with open(deltaR_path, "r", encoding="utf-8") as f:
            delta_R: List[float] = json.load(f)
        self.delta_R = delta_R
        num_layers = len(delta_R)

        # Identify layers & Select Top-K
        pos_indices = [i for i, v in enumerate(delta_R) if v > 0]
        neg_indices = [i for i, v in enumerate(delta_R) if v < 0]

        # Positive: Sort Descending (Highest Delta R)
        self.pos_top = sorted(pos_indices, key=lambda i: delta_R[i], reverse=True)[:top_k]
        # Negative: Sort Ascending (Most Negative Delta R)
        self.neg_top = sorted(neg_indices, key=lambda i: delta_R[i])[:top_k]

        # Determine layers to modulate
        if self.modulation_mode == "positive":
            self.selected_idx = list(dict.fromkeys(self.pos_top))
        elif self.modulation_mode == "negative":
            self.selected_idx = list(dict.fromkeys(self.neg_top))
        else:
            self.selected_idx = list(dict.fromkeys(self.pos_top + self.neg_top))

        # Initialize Trainable Gates
        self.gate_logits = torch.nn.ParameterList()
        for i in range(num_layers):
            if i in self.selected_idx:
                init_val = init_gate_logit_pos if delta_R[i] > 0 else init_gate_logit_neg
                p = torch.nn.Parameter(torch.tensor(init_val))
            else:
                p = torch.nn.Parameter(torch.tensor(-20.0), requires_grad=False)
            self.gate_logits.append(p)

        self._layer_scale_buffers = {} # For logging
        self._register_modulation_hooks()

        logging.info(f"🔵 Boost Layers (Top-{top_k}): {self.pos_top}")
        logging.info(f"🔴 Mute Layers (Top-{top_k}): {self.neg_top}")

    def _register_modulation_hooks(self):
        """Injects modulation logic into the MLP forward pass."""
        for idx in self.selected_idx:
            layer = self.model.model.layers[idx]
            original_forward = layer.mlp.forward
            delta_val = self.delta_R[idx]

            # Closure to capture variables
            def get_hook(orig_fwd, layer_i, d_val):
                def modulated_forward(x):
                    logit = self.gate_logits[layer_i]
                    g = torch.sigmoid(logit)
                    
                    if d_val > 0 and self.modulation_mode in ["positive", "both"]:
                        lo, hi = self.boost_range
                        scale = lo + (hi - lo) * g
                    elif d_val < 0 and self.modulation_mode in ["negative", "both"]:
                        lo, hi = self.mute_range
                        scale = hi - (hi - lo) * g
                    else:
                        scale = torch.tensor(1.0, device=x.device, dtype=x.dtype)
                    
                    self._layer_scale_buffers[layer_i] = scale.detach().item()
                    return orig_fwd(x) * scale
                return modulated_forward

            layer.mlp.forward = get_hook(original_forward, idx, delta_val)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    @torch.no_grad()
    def get_gate_stats(self):
        stats = {"gates": [], "scales": []}
        for i, p in enumerate(self.gate_logits):
            if p.requires_grad:
                stats["gates"].append(torch.sigmoid(p).item())
                stats["scales"].append(self._layer_scale_buffers.get(i, 1.0))
            else:
                stats["gates"].append(None)
                stats["scales"].append(None)
        return stats