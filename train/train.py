# train.py
import os
import json
import argparse
import logging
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
from utils import setup_logging, seed_everything, save_config
from dataset import ParallelTranslateDataset, data_collator
from modeling_ladm import DualAdaptiveLanguageModulation

def main():
    parser = argparse.ArgumentParser(description="LaDM + LoRA Fine-tuning")
    
    # Paths
    parser.add_argument("--model_path", type=str, required=True, help="Base model path")
    parser.add_argument("--src_file", type=str, required=True, help="Source text file")
    parser.add_argument("--tgt_file", type=str, required=True, help="Target text file")
    parser.add_argument("--deltaR_path", type=str, required=True, help="Delta R analysis JSON")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")

    # Hyperparams
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--gate_lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)

    # LaDM Specifics
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--boost_range", type=str, default="1.02,1.06")
    parser.add_argument("--mute_range", type=str, default="0.90,0.95")
    parser.add_argument("--gate_l2", type=float, default=0.01)

    args = parser.parse_args()

    # 1. Setup
    setup_logging(args.output_dir)
    seed_everything(args.seed)
    save_config(args, args.output_dir)
    accelerator = Accelerator()

    # 2. Data
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    dataset = ParallelTranslateDataset(args.src_file, args.tgt_file, tokenizer)
    dataloader = DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        collate_fn=lambda b: data_collator(b, tokenizer.pad_token_id),
        num_workers=4
    )

    # 3. Model & Wrapper
    logging.info("Loading Model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )

    ladm_wrapper = DualAdaptiveLanguageModulation(
        base_model,
        args.deltaR_path,
        top_k=args.top_k,
        boost_range=tuple(map(float, args.boost_range.split(","))),
        mute_range=tuple(map(float, args.mute_range.split(",")))
    )

    # 4. LoRA
    peft_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    # Apply LoRA to the underlying model
    model = get_peft_model(ladm_wrapper.model, peft_config)
    model.print_trainable_parameters()

    # 5. Optimizer (Split Groups)
    gate_params = [p for n, p in model.named_parameters() if p.requires_grad and "gate_logits" in n]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and "gate_logits" not in n]

    optimizer = AdamW([
        {"params": other_params, "lr": args.lr},
        {"params": gate_params, "lr": args.gate_lr}
    ])
    
    total_steps = len(dataloader) * args.num_train_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, 100, total_steps)

    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model, optimizer, dataloader, scheduler
    )

    # 6. Training Loop
    logging.info("🚀 Starting Training...")
    global_step = 0
    gate_history = []

    model.train()
    for epoch in range(1, args.num_train_epochs + 1):
        epoch_loss = 0
        for batch in dataloader:
            outputs = model(**batch)
            loss = outputs.loss

            # L2 Reg on Gates
            if args.gate_l2 > 0:
                loss += args.gate_l2 * sum(p.pow(2).mean() for p in gate_params)

            accelerator.backward(loss)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            global_step += 1
            
            if global_step % 50 == 0:
                logging.info(f"Epoch {epoch} | Step {global_step} | Loss: {loss.item():.4f}")

        # Epoch End
        avg_loss = epoch_loss / len(dataloader)
        gate_stats = ladm_wrapper.get_gate_stats()
        gate_history.append({"epoch": epoch, "stats": gate_stats})
        
        logging.info(f"✅ Epoch {epoch} Done | Avg Loss: {avg_loss:.4f}")
        
        # Save Gate History
        with open(os.path.join(args.output_dir, "gate_history.json"), "w") as f:
            json.dump(gate_history, f, indent=2)

        # Save Checkpoint
        accelerator.wait_for_everyone()
        save_path = os.path.join(args.output_dir, f"checkpoint-epoch-{epoch}")
        accelerator.unwrap_model(model).save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)

if __name__ == "__main__":
    main()