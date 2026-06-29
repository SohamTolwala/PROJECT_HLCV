#!/usr/bin/env python
"""
E1 Phase A — activation extraction (GPU).

One forward pass per patch on the frozen Qwen2.5-VL-3B. For each patch we cache:
  * residual stream at EVERY layer, last-token position   -> features[N, L, D]
  * model prediction (argmax over class first-tokens)      -> pred
  * softmax confidence of that prediction                  -> conf
  * ground-truth label / correctness / train-test split    -> true, correct, split

Caching all layers makes E2's layer sweep free (no second GPU pass).
Uses the SAME zero-shot prompt as E0, so the probe predicts failure of the
exact configuration we baselined.

Cluster run (reuses execute.sh + e1_extract.sub):
    arguments = e1_extract.py --data_root /home/.../DeepPCB/PCBData --out_prefix e1_cache

Smoke first:
    arguments = e1_extract.py --data_root .../PCBData --out_prefix e1_smoke --limit 50
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from numpy.lib.format import open_memmap
from qwen_vl_utils import process_vision_info

from e0_zero_shot import (load_deeppcb_patches, load_model,
                          build_class_token_ids, CLASS_NAMES, PROMPT_ZERO_SHOT)


def read_split_sources(data_root):
    """Map each image (relative path) to 'train'/'test' via DeepPCB split files."""
    split = {}
    for name, fname in (("train", "trainval.txt"), ("test", "test.txt")):
        p = os.path.join(data_root, fname)
        if not os.path.exists(p):
            continue
        for line in open(p):
            parts = line.split()
            if parts:
                split[parts[0].strip()] = name  # first token = tested-image path
    print(f"[split] read {len(split)} entries from split files")
    return split


def fallback_split(source):
    """Deterministic group-level split if split files are missing (no leakage)."""
    group = source.split("/")[0]  # e.g. 'group00041'
    digits = "".join(ch for ch in group if ch.isdigit()) or "0"
    return "train" if int(digits) % 10 < 7 else "test"


@torch.no_grad()
def extract_one(model, processor, patch, class_token_ids):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": patch},
        {"type": "text", "text": PROMPT_ZERO_SHOT},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt").to(model.device)

    out = model(**inputs, output_hidden_states=True, use_cache=False)

    # Prediction + softmax confidence from last-position logits over class tokens.
    last_logits = out.logits[0, -1, :].float()
    probs = torch.softmax(last_logits, dim=-1)
    cp = {n: probs[t].item() for n, t in class_token_ids.items()}
    tot = sum(cp.values())
    cp = {n: (p / tot if tot > 0 else p) for n, p in cp.items()}
    pred = max(cp, key=cp.get)
    conf = cp[pred]

    # Residual stream, last token, every layer: (L+1, D).
    hs = torch.stack([h[0, -1, :] for h in out.hidden_states], dim=0)
    return hs.float().cpu().numpy().astype(np.float16), pred, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--model_id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--quant", default=None, choices=[None, "4bit", "8bit"],
                    help="4bit for 8GB laptop GPUs")
    ap.add_argument("--lora_path", default=None,
                    help="path to a trained LoRA adapter (fine-tuned activations)")
    ap.add_argument("--out_prefix", default="e1_cache")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pad", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    samples = load_deeppcb_patches(args.data_root, pad=args.pad, seed=args.seed)
    if args.limit > 0:
        random.seed(args.seed)
        random.shuffle(samples)
        samples = samples[:args.limit]
        print(f"[main] limited to {len(samples)} patches")

    split_map = read_split_sources(args.data_root)
    model, processor = load_model(args.model_id, quant=args.quant,
                                  lora_path=args.lora_path)
    cti = build_class_token_ids(processor)

    N = len(samples)
    feats = None  # opened after first patch reveals (L, D)
    preds, confs, trues, corrects, splits, sources = [], [], [], [], [], []
    feat_path = f"{args.out_prefix}_features.npy"
    meta_path = f"{args.out_prefix}_meta.npz"

    t0 = time.time()
    for i, s in enumerate(samples):
        hs, pred, conf = extract_one(model, processor, s["patch"], cti)
        if feats is None:
            L, D = hs.shape
            feats = open_memmap(feat_path, mode="w+", dtype=np.float16,
                                shape=(N, L, D))
            print(f"[extract] features shape = ({N}, {L}, {D}) -> {feat_path}")
        feats[i] = hs

        preds.append(pred); confs.append(conf); trues.append(s["label"])
        corrects.append(int(pred == s["label"]))
        sp = split_map.get(s["source"])
        splits.append(sp if sp else fallback_split(s["source"]))
        sources.append(s["source"])

        if (i + 1) % 200 == 0 or i + 1 == N:
            feats.flush()
            np.savez(meta_path, pred=np.array(preds), conf=np.array(confs),
                     true=np.array(trues), correct=np.array(corrects),
                     split=np.array(splits), source=np.array(sources))
            eta = (time.time() - t0) / (i + 1) * (N - i - 1)
            acc = np.mean(corrects)
            print(f"  [{i+1}/{N}] acc_so_far={acc:.3f} "
                  f"elapsed={time.time()-t0:.0f}s ETA={eta:.0f}s")

    feats.flush()
    splits = np.array(splits)
    print(f"\n[done] {N} patches in {time.time()-t0:.0f}s | "
          f"overall acc={np.mean(corrects):.3f} | "
          f"train={int((splits=='train').sum())} test={int((splits=='test').sum())}")
    print(f"saved {feat_path} and {meta_path}")


if __name__ == "__main__":
    main()