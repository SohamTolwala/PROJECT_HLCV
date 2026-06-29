#!/usr/bin/env python
"""
E0 — Zero-shot baseline for VLM PCB defect classification.

Colab setup (run these in a cell before this script):
    !pip install -q torch torchvision transformers accelerate qwen-vl-utils pillow
    !git clone https://github.com/tangsanli5201/DeepPCB.git

Then run this script:
    !python e0_zero_shot.py --data_root DeepPCB/PCBData --limit 20

Remove --limit to run on the full dataset.
Results are saved to e0_results.json for analysis.
"""

import argparse
import glob
import json
import os
import random
import time

import torch
from PIL import Image


# ── Constants ────────────────────────────────────────────────────────────────

DEEPPCB_CLASSES = {1: "open", 2: "short", 3: "mousebite",
                   4: "spur", 5: "copper", 6: "pin-hole"}
CLASS_NAMES = list(DEEPPCB_CLASSES.values()) + ["none"]

PROMPT_ZERO_SHOT = (
    "You are inspecting a cropped patch from a printed circuit board (PCB). "
    "Classify the defect visible in this patch as exactly one of: "
    "open, short, mousebite, spur, copper, pin-hole. "
    "If there is no defect, answer none. "
    "Reply with a single word only."
)


# ── Dataset ──────────────────────────────────────────────────────────────────

def parse_annotation(txt_path):
    """Parse DeepPCB annotation file. Each line: x1 y1 x2 y2 type (1-6)."""
    boxes = []
    with open(txt_path) as f:
        for line in f:
            parts = line.replace(",", " ").split()  # robust to comma OR space
            if len(parts) < 5:
                continue
            x1, y1, x2, y2, t = (int(float(p)) for p in parts[:5])
            boxes.append({"bbox": (x1, y1, x2, y2), "type": t,
                          "label": DEEPPCB_CLASSES.get(t, f"unknown_{t}")})
    return boxes


def crop_patch(img, bbox, pad=16, min_side=128):
    """Crop bbox with padding from img, upscale small patches."""
    W, H = img.size
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(W, x2 + pad), min(H, y2 + pad)
    patch = img.crop((x1, y1, x2, y2)).convert("RGB")
    w, h = patch.size
    longer = max(w, h)
    if longer < min_side and longer > 0:
        s = min_side / longer
        patch = patch.resize((max(1, int(w * s)), max(1, int(h * s))),
                             Image.BICUBIC)
    return patch


def sample_none_patch(img, defect_boxes, pad=16, min_side=128, attempts=50):
    """Sample a random crop from img that doesn't overlap any defect box."""
    W, H = img.size
    if not defect_boxes:
        # No defects annotated — any crop is "none".
        bw, bh = 60, 60
    else:
        # Use average defect-box size as crop size.
        widths = [b["bbox"][2] - b["bbox"][0] for b in defect_boxes]
        heights = [b["bbox"][3] - b["bbox"][1] for b in defect_boxes]
        bw = max(8, int(sum(widths) / len(widths)))
        bh = max(8, int(sum(heights) / len(heights)))

    for _ in range(attempts):
        nx = random.randint(0, max(0, W - bw))
        ny = random.randint(0, max(0, H - bh))
        # Check no overlap with any defect bbox.
        overlap = False
        for b in defect_boxes:
            bx1, by1, bx2, by2 = b["bbox"]
            if not (nx + bw < bx1 or nx > bx2 or ny + bh < by1 or ny > by2):
                overlap = True
                break
        if not overlap:
            return crop_patch(img, (nx, ny, nx + bw, ny + bh), pad, min_side)
    return None  # couldn't find a non-overlapping region


def load_deeppcb_patches(data_root, pad=16, none_per_image=1, seed=42):
    """
    Walk DeepPCB/PCBData, extract defect patches + 'none' patches.
    Returns list of dicts: {patch: PIL, label: str, source: str}.
    """
    random.seed(seed)
    test_imgs = sorted(glob.glob(os.path.join(data_root, "**", "*_test.jpg"),
                                 recursive=True))
    print(f"[dataset] found {len(test_imgs)} test images under {data_root}")

    def derive_ann_path(img_path):
        # DeepPCB keeps annotations in a sibling '<dir>_not' directory:
        #   group00041/00041/00041000_test.jpg
        #   group00041/00041_not/00041000.txt
        d = os.path.dirname(img_path)
        base = os.path.basename(img_path).replace("_test.jpg", ".txt")
        for cand in (os.path.join(d + "_not", base),      # canonical
                     os.path.join(d, base),               # same-dir fallback
                     img_path.replace("_test.jpg", ".txt")):
            if os.path.exists(cand):
                return cand
        return None

    if test_imgs:  # one-time diagnostic so a wrong convention is obvious
        ex = test_imgs[0]
        ex_ann = derive_ann_path(ex)
        print(f"[dataset] example image : {ex}")
        print(f"[dataset] resolved annot: {ex_ann}")
        if ex_ann:
            with open(ex_ann) as f:
                first_lines = [next(f, "").rstrip() for _ in range(2)]
            print(f"[dataset] raw annot lines: {first_lines}")

    samples = []
    class_counts = {c: 0 for c in CLASS_NAMES}
    skipped = 0

    for img_path in test_imgs:
        ann_path = derive_ann_path(img_path)
        if ann_path is None:
            skipped += 1
            continue
        boxes = parse_annotation(ann_path)
        if not boxes:
            skipped += 1
            continue
        img = Image.open(img_path)

        # Defect patches.
        for b in boxes:
            patch = crop_patch(img, b["bbox"], pad)
            samples.append({"patch": patch, "label": b["label"],
                            "source": os.path.relpath(img_path, data_root),
                            "bbox": b["bbox"]})
            class_counts[b["label"]] += 1

        # None patches from the same test image.
        for _ in range(none_per_image):
            none_p = sample_none_patch(img, boxes, pad)
            if none_p is not None:
                samples.append({"patch": none_p, "label": "none",
                                "source": os.path.relpath(img_path, data_root),
                                "bbox": None})
                class_counts["none"] += 1

    print(f"[dataset] {len(samples)} patches extracted "
          f"(skipped {skipped} images w/o annotations)")
    print(f"[dataset] class counts: {class_counts}")
    return samples


# ── Model ────────────────────────────────────────────────────────────────────

def load_model(model_id, quant=None, lora_path=None):
    """Load Qwen2.5-VL and processor.

    quant: None -> full bf16/fp16 (needs ~7.5GB VRAM)
           '4bit' -> NF4 (~2.3GB, for 8GB laptops); '8bit' -> ~4GB
    lora_path: optional path to a trained LoRA adapter to load on top
               (for caching fine-tuned activations).
    Returns (model, processor).
    """
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    compute_dtype = (torch.bfloat16 if torch.cuda.is_available()
                     and torch.cuda.is_bf16_supported() else torch.float16)
    kwargs = {"device_map": "auto"}
    if quant in ("4bit", "8bit"):
        from transformers import BitsAndBytesConfig
        if quant == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True)
        else:
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        kwargs["torch_dtype"] = compute_dtype

    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    if lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
        print(f"[model] loaded LoRA adapter from {lora_path}")
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] loaded in {time.time() - t0:.1f}s | {n_params/1e9:.2f}B params "
          f"| quant={quant or 'none'} | lora={'yes' if lora_path else 'no'} "
          f"| compute={compute_dtype} | device={next(model.parameters()).device}")
    return model, processor


def build_class_token_ids(processor):
    """Map each class name to its first token ID for softmax extraction."""
    tok = processor.tokenizer
    mapping = {}
    for name in CLASS_NAMES:
        ids = tok.encode(name, add_special_tokens=False)
        mapping[name] = ids[0]  # first sub-token
        if len(ids) > 1:
            print(f"  note: '{name}' tokenizes to {len(ids)} tokens "
                  f"({tok.convert_ids_to_tokens(ids)}), using first token "
                  f"as proxy")
    return mapping


def classify_patch(model, processor, patch_pil, prompt, class_token_ids,
                   max_new_tokens=16):
    """
    Run zero-shot classification on a single patch.
    Returns dict with predicted label, generated text, and per-class
    softmax confidence.
    """
    from qwen_vl_utils import process_vision_info

    messages = [{"role": "user", "content": [
        {"type": "image", "image": patch_pil},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            output_scores=True, return_dict_in_generate=True)

    # Decode generated text.
    trimmed = outputs.sequences[0][inputs.input_ids.shape[1]:]
    gen_text = processor.tokenizer.decode(trimmed, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False
                                          ).strip().lower()

    # Softmax confidence from first generated token's logits.
    first_logits = outputs.scores[0][0]  # (vocab_size,)
    probs = torch.softmax(first_logits, dim=-1)
    class_probs_raw = {name: probs[tid].item()
                       for name, tid in class_token_ids.items()}
    total = sum(class_probs_raw.values())
    class_probs = ({name: p / total for name, p in class_probs_raw.items()}
                   if total > 0 else class_probs_raw)

    # Predicted label = argmax of normalized class probs.
    pred_softmax = max(class_probs, key=class_probs.get)

    # Also parse the generated text for a class name (text-based prediction).
    pred_text = "unknown"
    for name in CLASS_NAMES:
        if name in gen_text:
            pred_text = name
            break

    return {
        "gen_text": gen_text,
        "pred_text": pred_text,
        "pred_softmax": pred_softmax,
        "confidence_softmax": class_probs[pred_softmax],
        "class_probs": class_probs,
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True,
                    help="path to DeepPCB/PCBData")
    ap.add_argument("--model_id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--limit", type=int, default=0,
                    help="max patches to process (0 = all)")
    ap.add_argument("--pad", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="e0_results.json")
    args = ap.parse_args()

    # 1. Load data.
    samples = load_deeppcb_patches(args.data_root, pad=args.pad, seed=args.seed)
    if args.limit > 0:
        random.seed(args.seed)
        random.shuffle(samples)
        samples = samples[:args.limit]
        print(f"[main] limited to {len(samples)} patches for this run")

    # 2. Load model.
    model, processor = load_model(args.model_id)
    class_token_ids = build_class_token_ids(processor)

    # 3. Run inference.
    results = []
    correct_text = 0
    correct_softmax = 0
    t_start = time.time()

    for i, s in enumerate(samples):
        out = classify_patch(model, processor, s["patch"], PROMPT_ZERO_SHOT,
                             class_token_ids)
        is_correct_text = (out["pred_text"] == s["label"])
        is_correct_softmax = (out["pred_softmax"] == s["label"])
        correct_text += int(is_correct_text)
        correct_softmax += int(is_correct_softmax)

        result = {
            "idx": i,
            "true_label": s["label"],
            "source": s["source"],
            **{k: v for k, v in out.items() if k != "patch"},
            "correct_text": is_correct_text,
            "correct_softmax": is_correct_softmax,
        }
        results.append(result)

        elapsed = time.time() - t_start
        eta = (elapsed / (i + 1)) * (len(samples) - i - 1)
        print(f"  [{i + 1}/{len(samples)}] "
              f"true={s['label']:10s} pred_text={out['pred_text']:10s} "
              f"pred_sm={out['pred_softmax']:10s} "
              f"conf={out['confidence_softmax']:.3f} "
              f"gen={out['gen_text']!r:30s} "
              f"{'✓' if is_correct_text else '✗'}  "
              f"(ETA {eta:.0f}s)")

    # 4. Summary.
    n = len(results)
    acc_text = correct_text / n if n else 0
    acc_softmax = correct_softmax / n if n else 0
    print(f"\n{'=' * 60}")
    print(f"E0 zero-shot results ({n} patches)")
    print(f"  accuracy (text parse) : {acc_text:.3f} ({correct_text}/{n})")
    print(f"  accuracy (softmax)    : {acc_softmax:.3f} ({correct_softmax}/{n})")
    print(f"  total time            : {time.time() - t_start:.1f}s")
    print(f"{'=' * 60}")

    # Per-class breakdown.
    from collections import Counter
    per_class = {}
    for name in CLASS_NAMES:
        cls_results = [r for r in results if r["true_label"] == name]
        if not cls_results:
            continue
        c = sum(1 for r in cls_results if r["correct_text"])
        pred_dist = Counter(r["pred_text"] for r in cls_results)
        per_class[name] = {"n": len(cls_results), "correct": c,
                           "acc": c / len(cls_results),
                           "pred_distribution": dict(pred_dist)}
        print(f"  {name:12s}: {c}/{len(cls_results)} = {c / len(cls_results):.2f}  "
              f"preds → {dict(pred_dist)}")

    # 5. Save.
    save_data = {
        "args": vars(args),
        "summary": {"n": n, "acc_text": acc_text, "acc_softmax": acc_softmax,
                     "per_class": per_class},
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\nresults saved to {args.out}")


if __name__ == "__main__":
    main()