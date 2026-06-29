#!/usr/bin/env python
"""
LoRA (QLoRA) fine-tuning of Qwen2.5-VL-3B on DeepPCB patch classification.

Trains LoRA adapters on the 4-bit model (only feasible way on 8 GB VRAM).
Uses the SAME zero-shot prompt as every other experiment, and the SAME train
split, so the fine-tuned model's activations are directly comparable to the
frozen ones cached in E1.

After training, re-run extraction with the adapter:
    python e1_extract.py --data_root ... --quant 4bit \
        --lora_path output/lora_adapter --out_prefix output/e1_ft_cache
(then the same probes on the _ft_ cache, and diff vs frozen.)

Install:
    pip install peft

Usage:
    python lora_finetune.py --data_root DeepPCB/PCBData \
        --out_dir output/lora_adapter --epochs 2

Smoke:
    python lora_finetune.py --data_root DeepPCB/PCBData \
        --out_dir output/lora_smoke --limit 100 --epochs 1
"""

import argparse
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (Qwen2_5_VLForConditionalGeneration, AutoProcessor,
                          BitsAndBytesConfig, TrainingArguments, Trainer)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info

from e0_zero_shot import load_deeppcb_patches, PROMPT_ZERO_SHOT


# ── Dataset ──────────────────────────────────────────────────────────────────

class PCBChatDataset(Dataset):
    """Each item: a patch + the zero-shot prompt, target = the true class word."""

    def __init__(self, samples, processor):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        # Full chat: user (image+prompt) -> assistant (true label).
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": s["patch"]},
                {"type": "text", "text": PROMPT_ZERO_SHOT}]},
            {"role": "assistant", "content": [
                {"type": "text", "text": s["label"]}]},
        ]
        return messages


def make_collate(processor):
    """Collate a batch of chat message-lists into model inputs with masked labels."""
    def collate(batch):
        texts, image_lists = [], []
        for messages in batch:
            text = processor.apply_chat_template(messages, tokenize=False,
                                                 add_generation_prompt=False)
            texts.append(text)
            imgs, _ = process_vision_info(messages)
            image_lists.append(imgs)

        inputs = processor(text=texts, images=image_lists, padding=True,
                           return_tensors="pt")
        labels = inputs["input_ids"].clone()
        # Mask padding.
        labels[labels == processor.tokenizer.pad_token_id] = -100
        # Mask the prompt portion: only train on the assistant's answer tokens.
        # We approximate by masking everything before the last assistant turn's
        # content. Qwen marks assistant content after '<|im_start|>assistant\n'.
        assistant_tok = processor.tokenizer(
            "<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        for i in range(labels.shape[0]):
            ids = inputs["input_ids"][i].tolist()
            cut = _find_subseq_end(ids, assistant_tok)
            if cut is not None:
                labels[i, :cut] = -100
        inputs["labels"] = labels
        return inputs
    return collate


def _find_subseq_end(seq, sub):
    """Return index just after the last occurrence of `sub` in `seq`, or None."""
    n, m = len(seq), len(sub)
    last = None
    for i in range(n - m + 1):
        if seq[i:i + m] == sub:
            last = i + m
    return last


# ── Model ────────────────────────────────────────────────────────────────────

def load_4bit_for_training(model_id):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    return model


def add_lora(model, r=16, alpha=32, dropout=0.05):
    # Target the LM attention + MLP projections (not the vision tower) so we
    # change how the model REASONS/VERBALIZES over what it sees — directly
    # relevant to the perception-vs-verbalization question.
    lora = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--model_id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--out_dir", default="output/lora_adapter")
    ap.add_argument("--e1_prefix", default="output/e1_cache",
                    help="used to read the train/test split for consistency")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pad", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    # Load patches, keep ONLY the train split (same split as E1).
    samples = load_deeppcb_patches(args.data_root, pad=args.pad, seed=args.seed)
    meta = np.load(f"{args.e1_prefix}_meta.npz", allow_pickle=True)
    train_sources = set(meta["source"][meta["split"] == "train"].tolist())
    train_samples = [s for s in samples if s["source"] in train_sources]
    print(f"[data] {len(train_samples)} train patches "
          f"(of {len(samples)} total)")
    if args.limit > 0:
        random.shuffle(train_samples)
        train_samples = train_samples[:args.limit]
        print(f"[data] limited to {len(train_samples)} (smoke)")

    processor = AutoProcessor.from_pretrained(args.model_id)
    model = load_4bit_for_training(args.model_id)
    model = add_lora(model, r=args.r)
    model.config.use_cache = False

    dataset = PCBChatDataset(train_samples, processor)
    collate = make_collate(processor)

    targs = TrainingArguments(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=20,
        save_strategy="epoch",
        report_to="none",
        gradient_checkpointing=True,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=dataset,
                      data_collator=collate)

    t0 = time.time()
    trainer.train()
    print(f"[done] trained in {(time.time()-t0)/60:.1f} min")

    model.save_pretrained(args.out_dir)
    processor.save_pretrained(args.out_dir)
    print(f"[saved] LoRA adapter -> {args.out_dir}")
    print("Next: re-run e1_extract.py with --lora_path", args.out_dir)


if __name__ == "__main__":
    main()