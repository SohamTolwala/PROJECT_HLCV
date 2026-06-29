#!/usr/bin/env python
"""
E3/E4 — Corruption extraction pass.

Applies 4 corruption types × 5 severity levels to the TEST split patches
from the E1 cache, runs one forward pass per corrupted patch, and saves
one activation cache per (corruption, severity) condition.

Reuses: e0_zero_shot.py (dataset loader, model loader, class token ids)
Reads:  e1_cache_meta.npz  (to identify test split + true labels)
Reads:  DeepPCB/PCBData    (to reload the original PIL patches)
Writes: corrupt_caches/<corruption>_s<severity>_{features.npy,meta.npz}

Runtime: ~3 hrs on RTX 4060 Laptop (4-bit, ~0.16s/patch,
         3376 patches × 20 conditions).

Usage:
    python e3_corrupt_extract.py --data_root DeepPCB/PCBData \
           --e1_prefix e1_cache --out_dir corrupt_caches

Smoke (one condition, 50 patches):
    python e3_corrupt_extract.py --data_root DeepPCB/PCBData \
           --e1_prefix e1_cache --out_dir corrupt_caches \
           --corruption blur --severities 3 --limit 50
"""

import argparse
import os
import time

import numpy as np
import torch
from numpy.lib.format import open_memmap
from PIL import Image, ImageFilter, ImageEnhance

from e0_zero_shot import (load_deeppcb_patches, load_model,
                          build_class_token_ids, CLASS_NAMES, PROMPT_ZERO_SHOT)
from qwen_vl_utils import process_vision_info

# ── Corruption implementations ────────────────────────────────────────────────
# Severity 1 = mildest, 5 = most severe.  Parameters chosen to match the
# spirit of Hendrycks & Dietterich (2019) at these five discrete steps.

def corrupt_blur(img, severity):
    radius = [0.5, 1.0, 2.0, 3.5, 5.0][severity - 1]
    return img.filter(ImageFilter.GaussianBlur(radius=radius))

def corrupt_noise(img, severity):
    sigma = [0.02, 0.05, 0.10, 0.18, 0.30][severity - 1]
    arr = np.array(img).astype(np.float32) / 255.0
    arr += np.random.randn(*arr.shape) * sigma
    arr = np.clip(arr, 0, 1)
    return Image.fromarray((arr * 255).astype(np.uint8))

def corrupt_brightness(img, severity):
    factor = [0.8, 0.6, 0.4, 0.2, 0.1][severity - 1]
    return ImageEnhance.Brightness(img).enhance(factor)

def corrupt_warp(img, severity):
    """Elastic-style warp via a coarse random displacement grid."""
    from PIL import ImageTransform
    amplitude = [2, 4, 7, 12, 18][severity - 1]
    np.random.seed(42)        # deterministic: same warp for all patches
    W, H = img.size
    # Build a 4-point affine-like distortion as a simple approximation
    dx = (np.random.rand(4) * 2 - 1) * amplitude
    dy = (np.random.rand(4) * 2 - 1) * amplitude
    data = (
        dx[0], dy[0], dx[1], dy[1],
        dx[2], dy[2], dx[3], dy[3],
    )
    return img.transform(img.size, Image.QUAD,
                         (0 + dx[0], 0 + dy[0],
                          0 + dx[1], H + dy[1],
                          W + dx[2], H + dy[2],
                          W + dx[3], 0 + dy[3]),
                         Image.BICUBIC)

CORRUPTIONS = {
    "blur":       corrupt_blur,
    "noise":      corrupt_noise,
    "brightness": corrupt_brightness,
    "warp":       corrupt_warp,
}
ALL_CORRUPTIONS = list(CORRUPTIONS.keys())
ALL_SEVERITIES  = [1, 2, 3, 4, 5]


# ── Inference (identical to e1_extract.py) ───────────────────────────────────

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
    last_logits = out.logits[0, -1, :].float()
    probs = torch.softmax(last_logits, dim=-1)
    cp = {n: probs[t].item() for n, t in class_token_ids.items()}
    tot = sum(cp.values())
    cp = {n: p / tot for n, p in cp.items()}
    pred = max(cp, key=cp.get)
    conf = cp[pred]
    hs = torch.stack([h[0, -1, :] for h in out.hidden_states], dim=0)
    return hs.float().cpu().numpy().astype(np.float16), pred, conf


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root",  required=True)
    ap.add_argument("--e1_prefix",  default="output/e1_cache")
    ap.add_argument("--out_dir",    default="output/corrupt_caches")
    ap.add_argument("--model_id",   default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--quant",      default="4bit",
                    choices=[None, "4bit", "8bit"])
    ap.add_argument("--pad",        type=int, default=16)
    ap.add_argument("--seed",       type=int, default=42)
    ap.add_argument("--corruption", nargs="+", default=ALL_CORRUPTIONS,
                    choices=ALL_CORRUPTIONS)
    ap.add_argument("--severities", nargs="+", type=int,
                    default=ALL_SEVERITIES)
    ap.add_argument("--limit",      type=int, default=0,
                    help="limit patches per condition (smoke test)")
    args = ap.parse_args()

    # nargs="+" returns a list; normalise to always be lists of the right type.
    if isinstance(args.corruption, str):
        args.corruption = [args.corruption]
    if isinstance(args.severities, (int, str)):
        args.severities = [args.severities]
    args.severities = [int(s) for s in args.severities]
    args.corruption = [c for c in args.corruption if c in CORRUPTIONS]

    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(args.seed)

    # Load the test-split indices from the E1 cache so we use EXACTLY the
    # same patches and ordering as the probe evaluation.
    meta = np.load(f"{args.e1_prefix}_meta.npz", allow_pickle=True)
    te_mask = (meta["split"] == "test")
    te_sources = meta["source"][te_mask]
    te_true    = meta["true"][te_mask]
    print(f"[setup] test split: {te_mask.sum()} patches")

    # Reload ALL patches from disk (need PIL images for corruption).
    all_samples = load_deeppcb_patches(args.data_root, pad=args.pad,
                                       seed=args.seed)
    src_map = {s["source"]: s for s in all_samples}

    # Build ordered test-split sample list matching E1's ordering.
    test_samples = []
    for src, true in zip(te_sources, te_true):
        s = src_map.get(src)
        if s is not None:
            test_samples.append(s)
    print(f"[setup] matched {len(test_samples)}/{len(te_sources)} test patches")

    if args.limit > 0:
        test_samples = test_samples[:args.limit]
        print(f"[setup] limited to {args.limit} patches (smoke run)")

    N = len(test_samples)
    model, processor = load_model(args.model_id, quant=args.quant)
    cti = build_class_token_ids(processor)

    total_conditions = len(args.corruption) * len(args.severities)
    done_conditions  = 0
    t_global = time.time()

    for corruption in args.corruption:
        corrupt_fn = CORRUPTIONS[corruption]
        for severity in sorted(args.severities):
            tag = f"{corruption}_s{severity}"
            feat_path = os.path.join(args.out_dir, f"{tag}_features.npy")
            meta_path = os.path.join(args.out_dir, f"{tag}_meta.npz")

            if os.path.exists(meta_path):
                print(f"[skip] {tag} already exists")
                done_conditions += 1
                continue

            print(f"\n[{done_conditions+1}/{total_conditions}] "
                  f"corruption={corruption} severity={severity}")
            feats = None
            preds, confs, trues, corrects = [], [], [], []
            t0 = time.time()

            for i, s in enumerate(test_samples):
                patch_c = corrupt_fn(s["patch"].copy(), severity)
                hs, pred, conf = extract_one(model, processor, patch_c, cti)
                if feats is None:
                    L, D = hs.shape
                    feats = open_memmap(feat_path, mode="w+",
                                        dtype=np.float16, shape=(N, L, D))
                feats[i] = hs
                preds.append(pred); confs.append(conf)
                trues.append(s["label"])
                corrects.append(int(pred == s["label"]))

                if (i + 1) % 200 == 0 or i + 1 == N:
                    feats.flush()
                    np.savez(meta_path, pred=np.array(preds),
                             conf=np.array(confs), true=np.array(trues),
                             correct=np.array(corrects),
                             corruption=np.array([corruption]),
                             severity=np.array([severity]))
                    eta = (time.time()-t0)/(i+1)*(N-i-1)
                    print(f"  [{i+1}/{N}] "
                          f"acc={np.mean(corrects):.3f} ETA={eta:.0f}s")

            feats.flush()
            acc = np.mean(corrects)
            print(f"  done {tag}: acc={acc:.3f} "
                  f"in {time.time()-t0:.0f}s")
            done_conditions += 1

    elapsed = time.time() - t_global
    print(f"\n[all done] {done_conditions} conditions in "
          f"{elapsed/3600:.1f}h | caches in {args.out_dir}/")


if __name__ == "__main__":
    main()