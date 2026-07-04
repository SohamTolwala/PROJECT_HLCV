#!/usr/bin/env python
"""
E0.2 — Stronger prompt + the three confidence baselines the probe must beat:
softmax, verbalized, self-consistency.

Reuses the dataset + model code from e0_zero_shot.py (keep both files in the
same directory). Colab:

    !python e0_2_baselines.py --data_root DeepPCB/PCBData --limit 200 --k_sc 5

Per patch:
  * 1 greedy pass  -> prediction, softmax confidence (first class token),
                      verbalized confidence (model states 0-100)
  * k_sc sampled passes -> self-consistency vote + agreement fraction

The prompt asks for the class word FIRST so the softmax signal is extracted
the same way as E0 and the two prompts are directly comparable.
"""

import argparse
import json
import re
import time
from collections import Counter

import torch
from qwen_vl_utils import process_vision_info

from e0_zero_shot import (load_deeppcb_patches, load_model,
                          build_class_token_ids, CLASS_NAMES)

# One-line definitions to test whether the E0 "short" collapse is a prompt
# artifact or a real capability ceiling.
DEFINITIONS = (
    "- open: a break or gap in a copper track, splitting one conductor in two.\n"
    "- short: an unwanted copper bridge joining two separate conductors.\n"
    "- mousebite: a small notch bitten out of the edge of a conductor.\n"
    "- spur: a thin unwanted spike of copper protruding from a conductor.\n"
    "- copper: an isolated island of leftover (spurious) copper.\n"
    "- pin-hole: a small hole or void inside a conductor or pad.\n"
)

PROMPT_STRONG = (
    "You are an expert inspecting a small cropped patch from a printed circuit "
    "board. It contains at most one defect, of these types:\n" + DEFINITIONS +
    "If the patch shows a clean board with no defect, the class is none.\n\n"
    "First line: the class, a single word, one of "
    "open / short / mousebite / spur / copper / pin-hole / none.\n"
    "Second line: your confidence that this class is correct, an integer 0-100."
)


def parse_label(text):
    """First class name appearing in the generated text."""
    t = text.lower()
    # exact word match first, then substring fallback
    for name in CLASS_NAMES:
        if re.search(rf"\b{re.escape(name)}\b", t):
            return name
    for name in CLASS_NAMES:
        if name in t:
            return name
    return "unknown"


def parse_confidence(text):
    """First integer 0-100 in the text (the verbalized confidence)."""
    for m in re.finditer(r"\d{1,3}", text):
        v = int(m.group())
        if 0 <= v <= 100:
            return v
    return None


def build_inputs(processor, model, patch, prompt):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": patch},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    return processor(text=[text], images=image_inputs, videos=video_inputs,
                     padding=True, return_tensors="pt").to(model.device)


def classify(model, processor, patch, class_token_ids, k_sc, temperature,
             max_new_tokens):
    inputs = build_inputs(processor, model, patch, PROMPT_STRONG)
    prompt_len = inputs.input_ids.shape[1]

    # --- greedy: prediction + softmax + verbalized ---
    with torch.no_grad():
        g = model.generate(**inputs, max_new_tokens=max_new_tokens,
                           do_sample=False, output_scores=True,
                           return_dict_in_generate=True)
    gen_ids = g.sequences[0][prompt_len:]
    gen_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    first_logits = g.scores[0][0]
    probs = torch.softmax(first_logits, dim=-1)
    raw = {n: probs[tid].item() for n, tid in class_token_ids.items()}
    tot = sum(raw.values())
    class_probs = {n: (p / tot if tot > 0 else p) for n, p in raw.items()}
    pred_softmax = max(class_probs, key=class_probs.get)
    conf_softmax = class_probs[pred_softmax]

    pred_text = parse_label(gen_text)
    verbalized = parse_confidence(gen_text)

    # --- self-consistency: K sampled labels ---
    sc_pred, sc_agreement, sc_votes = None, None, None
    if k_sc > 0:
        with torch.no_grad():
            s = model.generate(**inputs, max_new_tokens=max_new_tokens,
                               do_sample=True, temperature=temperature,
                               top_p=0.9, num_return_sequences=k_sc)
        labels = []
        for seq in s:
            txt = processor.tokenizer.decode(seq[prompt_len:],
                                             skip_special_tokens=True)
            labels.append(parse_label(txt))
        votes = Counter(labels)
        sc_pred, top_n = votes.most_common(1)[0]
        sc_agreement = top_n / k_sc
        sc_votes = dict(votes)

    return {
        "gen_text": gen_text,
        "pred_text": pred_text,
        "pred_softmax": pred_softmax,
        "conf_softmax": conf_softmax,
        "verbalized_conf": verbalized,
        "sc_pred": sc_pred,
        "sc_agreement": sc_agreement,
        "sc_votes": sc_votes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--model_id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--k_sc", type=int, default=5, help="self-consistency samples")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_new_tokens", type=int, default=24)
    ap.add_argument("--pad", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="e0_2_results.json")
    args = ap.parse_args()

    samples = load_deeppcb_patches(args.data_root, pad=args.pad, seed=args.seed)
    if args.limit > 0:
        import random
        random.seed(args.seed)
        random.shuffle(samples)
        samples = samples[:args.limit]
        print(f"[main] limited to {len(samples)} patches")

    model, processor = load_model(args.model_id)
    class_token_ids = build_class_token_ids(processor)

    results = []
    n_greedy = n_sc = n_verb_ok = 0
    t0 = time.time()
    for i, s in enumerate(samples):
        out = classify(model, processor, s["patch"], class_token_ids,
                       args.k_sc, args.temperature, args.max_new_tokens)
        c_greedy = (out["pred_text"] == s["label"])
        c_sc = (out["sc_pred"] == s["label"]) if out["sc_pred"] else False
        n_greedy += int(c_greedy)
        n_sc += int(c_sc)
        n_verb_ok += int(out["verbalized_conf"] is not None)
        results.append({"idx": i, "true_label": s["label"], "source": s["source"],
                        **out, "correct_greedy": c_greedy, "correct_sc": c_sc})
        eta = (time.time() - t0) / (i + 1) * (len(samples) - i - 1)
        print(f"  [{i+1}/{len(samples)}] true={s['label']:10s} "
              f"greedy={out['pred_text']:10s} sc={str(out['sc_pred']):10s} "
              f"verb={str(out['verbalized_conf']):>4s} "
              f"sm={out['conf_softmax']:.2f} agree={out['sc_agreement']} "
              f"{'OK' if c_greedy else 'x'} (ETA {eta:.0f}s)")

    n = len(results)
    acc_greedy = n_greedy / n if n else 0
    acc_sc = n_sc / n if n else 0
    print(f"\n{'='*60}")
    print(f"E0.2 strong-prompt results ({n} patches, k_sc={args.k_sc})")
    print(f"  accuracy (greedy)          : {acc_greedy:.3f}")
    print(f"  accuracy (self-consistency): {acc_sc:.3f}")
    print(f"  verbalized-conf parse rate : {n_verb_ok}/{n}")
    print(f"  --- compare: E0 zero-shot acc was 0.135 ---")
    print(f"{'='*60}")

    # Per-class greedy accuracy.
    for name in CLASS_NAMES:
        cr = [r for r in results if r["true_label"] == name]
        if not cr:
            continue
        c = sum(1 for r in cr if r["correct_greedy"])
        pd = Counter(r["pred_text"] for r in cr)
        print(f"  {name:12s}: {c}/{len(cr)} = {c/len(cr):.2f}  preds {dict(pd)}")

    json.dump({"args": vars(args),
               "summary": {"n": n, "acc_greedy": acc_greedy, "acc_sc": acc_sc,
                            "verb_parse_rate": n_verb_ok / n if n else 0},
               "results": results},
              open(args.out, "w"), indent=2, default=str)
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()