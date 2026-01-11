# dataset.py
import torch
import logging
from torch.utils.data import Dataset

class ParallelTranslateDataset(Dataset):
    """
    Dataset for Supervised Fine-Tuning (SFT) on parallel corpora.
    Formats data into Instruction-Input-Response structure.
    """
    def __init__(self, src_file, tgt_file, tokenizer, tgt_lang="Vietnamese", max_len=256):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.tgt_lang = tgt_lang

        with open(src_file, 'r', encoding='utf-8') as f1, open(tgt_file, 'r', encoding='utf-8') as f2:
            self.src_lines = [l.strip() for l in f1 if l.strip()]
            self.tgt_lines = [l.strip() for l in f2 if l.strip()]

        assert len(self.src_lines) == len(self.tgt_lines), "Source and Target file lengths mismatch."
        logging.info(f"📘 Dataset Loaded: {len(self.src_lines)} pairs. Target Language: {self.tgt_lang}")

    def __len__(self):
        return len(self.src_lines)

    def __getitem__(self, idx):
        src_text = self.src_lines[idx]
        tgt_text = self.tgt_lines[idx]

        # Prompt Template (Standard Instruction Tuning)
        prompt = (
            f"### Instruction:\n"
            f"Translate the following text into {self.tgt_lang}.\n\n"
            f"### Input:\n{src_text}\n\n"
            f"### Response:\n"
        )

        # Tokenization
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        target_ids = self.tokenizer(tgt_text, add_special_tokens=False).input_ids

        # Construction: [Prompt] + [Target] + [EOS]
        input_ids = prompt_ids + target_ids + [self.tokenizer.eos_token_id]
        
        # Labels: Mask prompt with -100 (Train on Target only)
        labels = [-100] * len(prompt_ids) + target_ids + [self.tokenizer.eos_token_id]

        # Truncation
        if len(input_ids) > self.max_len:
            input_ids = input_ids[:self.max_len]
            labels = labels[:self.max_len]

        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels)
        }

def data_collator(batch, pad_token_id):
    """Dynamic padding for efficient batching."""
    input_ids = [b["input_ids"] for b in batch]
    labels = [b["labels"] for b in batch]
    
    input_ids_padded = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
    labels_padded = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
    attention_mask = input_ids_padded.ne(pad_token_id).long()
    
    return {
        "input_ids": input_ids_padded,
        "attention_mask": attention_mask,
        "labels": labels_padded
    }