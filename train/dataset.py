import torch
import logging
from torch.utils.data import Dataset

class ParallelTranslateDataset(Dataset):
    def __init__(self, src_file, tgt_file, tokenizer, tgt_lang="Vietnamese", max_len=256):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.tgt_lang = tgt_lang

        with open(src_file, 'r', encoding='utf-8') as f1, open(tgt_file, 'r', encoding='utf-8') as f2:
            self.src = [l.strip() for l in f1 if l.strip()]
            self.tgt = [l.strip() for l in f2 if l.strip()]

        if len(self.src) != len(self.tgt):
            raise ValueError(f" Source and target files have different line counts: {len(self.src)} vs {len(self.tgt)}")

        logging.info(f"Loaded parallel corpus {len(self.src)} pairs. Target language: {self.tgt_lang}")

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        zh = self.src[idx]
        tgt = self.tgt[idx]

        #  instruction / input / output three-part structure
        prompt = (
            f"### Instruction:\n"
            f"Translate the following Chinese text into {self.tgt_lang}.\n\n"
            f"### Input:\n{zh}\n\n"
            f"### Response:\n"
        )

        # Tokenize
        p_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        t_ids = self.tokenizer(tgt, add_special_tokens=False).input_ids

        # Concatenate input and labels (mask the prompt)
        input_ids = p_ids + t_ids + [self.tokenizer.eos_token_id]
        labels = [-100] * len(p_ids) + t_ids + [self.tokenizer.eos_token_id]

        # Truncate
        if len(input_ids) > self.max_len:
            input_ids = input_ids[:self.max_len]
            labels = labels[:self.max_len]

        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels)
        }

def data_collator(batch, pad_id):
    input_seqs = [b["input_ids"] for b in batch]
    label_seqs = [b["labels"] for b in batch]
    input_ids = torch.nn.utils.rnn.pad_sequence(input_seqs, batch_first=True, padding_value=pad_id)
    labels = torch.nn.utils.rnn.pad_sequence(label_seqs, batch_first=True, padding_value=-100)
    attn_mask = input_ids.ne(pad_id).long()
    return {"input_ids": input_ids, "attention_mask": attn_mask, "labels": labels}
