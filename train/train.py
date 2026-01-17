import os
import json
import logging
import argparse
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType
from accelerate import Accelerator

# Import local modules
from utils import setup_logging, seed_everything
from dataset import ParallelTranslateDataset, data_collator
from modeling_ladm import DualAdaptiveLanguageModulation

def build_model(
    model_name: str,
    deltaR_path: str = None,
    top_k: int = 3,
    init_gate_logit_pos: float = -0.3,
    init_gate_logit_neg: float = -1.0,
    modulation_mode: str = "both",
    boost_range: tuple = (1.03, 1.07),
    mute_range: tuple = (0.91, 0.96),
):
    logging.info("Loading Base Model...")
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
        attn_implementation="eager"
    )

    wrapper = None
    if deltaR_path:
        logging.info("Applying LaDM Hook...")
        wrapper = DualAdaptiveLanguageModulation(
            base,
            deltaR_path,
            top_k=top_k,
            init_gate_logit_pos=init_gate_logit_pos,
            init_gate_logit_neg=init_gate_logit_neg,
            modulation_mode=modulation_mode,
            boost_range=boost_range,
            mute_range=mute_range,
        )
        base = wrapper.get_model()

    logging.info("Applying LoRA...")
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj", "k_proj", "v_proj",
            "o_proj", "gate_proj",
            "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()
    return model, wrapper

def main():
    parser = argparse.ArgumentParser(description="Dual-mode ΔR Modulation + LoRA Fine-tuning (Hook Version)")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--src_file", type=str, required=True)
    parser.add_argument("--tgt_file", type=str, required=True)
    parser.add_argument("--deltaR_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--tgt_lang", type=str, default="Vietnamese")
    parser.add_argument("--num_train_epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--gate_lr", type=float, default=5e-5)

    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--init_gate_logit_pos", type=float, default=-0.3)
    parser.add_argument("--init_gate_logit_neg", type=float, default=-1.0)
    parser.add_argument("--modulation_mode", type=str, default="both", choices=["positive", "negative", "both"])
    parser.add_argument("--boost_range", type=str, default="1.02,1.06")
    parser.add_argument("--mute_range", type=str, default="0.90,0.95")
    parser.add_argument("--gate_l2", type=float, default=0.01)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    setup_logging(args.output_dir)
    seed_everything(args.seed)

    boost_range = tuple(map(float, args.boost_range.split(",")))
    mute_range = tuple(map(float, args.mute_range.split(",")))

    accelerator = Accelerator()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Dataset & Loader
    dataset = ParallelTranslateDataset(args.src_file, args.tgt_file, tokenizer, tgt_lang=args.tgt_lang)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=lambda b: data_collator(b, tokenizer.pad_token_id),
    )

    # Build Model (returns PEFT model and the LaDM wrapper instance)
    model, wrapper = build_model(
        args.model_path,
        args.deltaR_path,
        args.top_k,
        args.init_gate_logit_pos,
        args.init_gate_logit_neg,
        args.modulation_mode,
        boost_range,
        mute_range,
    )

    # ============== Optimizer Grouping (Keep original logic) ==============
    pos_gates, neg_gates = [], []
    if wrapper is not None:
        for i, p in enumerate(wrapper.language_mod_gate_logits):
            if not p.requires_grad:
                continue
            if wrapper.delta_R[i] > 0:
                pos_gates.append(p)
            else:
                neg_gates.append(p)

    gate_groups = []
    if pos_gates:
        gate_groups.append({"params": pos_gates, "lr": args.gate_lr * 2.0})
    if neg_gates:
        gate_groups.append({"params": neg_gates, "lr": args.gate_lr})

    # Exclude gate parameters, only take LoRA parameters
    # Note: model is the PEFT model, wrapper is externally mounted. gates are inside the wrapper.
    # model.parameters() currently contains only LoRA parameters and Base Model parameters (frozen), does not contain Gate
    other_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = AdamW([
        {"params": other_params, "lr": args.lr},
        *gate_groups,
    ])

    total_steps = len(loader) * args.num_train_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, 500, total_steps)

    model, optimizer, loader, scheduler = accelerator.prepare(model, optimizer, loader, scheduler)

    # ============== Training Loop ==============
    gate_history = {"epochs": []}
    logging.info("======== Training Started ========")
    logging.info(f"Total Steps: {total_steps}")

    model.train()
    global_step = 0

    for epoch in range(1, args.num_train_epochs + 1):
        epoch_loss = 0.0
        step_in_epoch = 0

        for batch in loader:
            outputs = model(**batch)
            loss = outputs.loss

            # Gate L2 Regularization
            if args.gate_l2 > 0 and wrapper is not None:
                reg = 0.0
                for p in wrapper.language_mod_gate_logits:
                    if p.requires_grad:
                        reg = reg + p.pow(2).mean()
                loss = loss + args.gate_l2 * reg

            accelerator.backward(loss)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            global_step += 1
            step_in_epoch += 1

            if global_step % args.log_interval == 0 and wrapper is not None:
                gates, scales = wrapper.snapshot_gates_and_scales()
                selected = [i for i in wrapper.selected_idx][:3]
                sel_g = [None if gates[i] is None else round(gates[i], 4) for i in selected]
                sel_s = [None if scales[i] is None else round(scales[i], 4) for i in selected]
                logging.info(
                    f"Epoch {epoch} | Step {global_step:6d} | loss: {loss.item():.4f} | "
                    f"sel_idx: {selected} | gates: {sel_g} | scales: {sel_s}"
                )

        # ============== Epoch Logging & Stats ==============
        avg_loss = epoch_loss / max(1, step_in_epoch)
        logging.info(f"Epoch {epoch} avg loss: {avg_loss:.4f}")

        if wrapper is not None:
            gates, scales = wrapper.snapshot_gates_and_scales()
            valid_g = [g for g in gates if isinstance(g, float)]
            valid_s = [s for s in scales if isinstance(s, float)]
            mean_g = sum(valid_g) / max(1, len(valid_g))
            mean_s = sum(valid_s) / max(1, len(valid_s))
            var_g = sum((g - mean_g) ** 2 for g in valid_g) / max(1, len(valid_g))
            var_s = sum((s - mean_s) ** 2 for s in valid_s) / max(1, len(valid_s))

            logging.info(
                f"Epoch {epoch} | gate_mean: {mean_g:.4f} var: {var_g:.6f} | scale_mean: {mean_s:.4f} var: {var_s:.6f}"
            )

            gate_history["epochs"].append({"epoch": epoch, "gates": gates, "scales": scales})
            with open(os.path.join(args.output_dir, f"epoch{epoch}_gates.json"), "w", encoding="utf-8") as f:
                json.dump({"gates_sigmoid": gates, "scales": scales}, f, indent=2, ensure_ascii=False)

        # Save Epoch Checkpoint (Only save LoRA, do not save Gate)
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            unwrapped = accelerator.unwrap_model(model)
            epoch_dir = os.path.join(args.output_dir, f"epoch{epoch}")
            unwrapped.save_pretrained(epoch_dir)
            tokenizer.save_pretrained(epoch_dir)

    # ============== Final Save ==============
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        
        # Only save Gate history JSON
        if wrapper is not None:
            with open(os.path.join(args.output_dir, "gate_history.json"), "w", encoding="utf-8") as f:
                json.dump(gate_history, f, indent=2, ensure_ascii=False)

    logging.info(f"Training completed. Model saved to {args.output_dir}")

if __name__ == "__main__":
    main()
