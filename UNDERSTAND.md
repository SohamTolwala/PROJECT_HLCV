# UNDERSTAND.md
### What the terms actually mean — mathematically and concretely

---

## 1. The architecture of Qwen2.5-VL in plain terms

Think of the model as a **pipeline with three stages**:

```
[PCB patch image]
       ↓
┌─────────────────────┐
│   Vision Encoder    │  ← turns pixels into a sequence of patch vectors
│   (ViT backbone)    │
└─────────────────────┘
       ↓  (image tokens, each a vector of dim D)
┌─────────────────────┐
│     Projector       │  ← maps image token dimension → language model dimension
│  (linear / MLP)     │
└─────────────────────┘
       ↓  (now same dimension as text tokens)
┌─────────────────────┐
│  Decoder (LLM)      │  ← N transformer layers, autoregressively generates text
│  N = 36 layers      │
└─────────────────────┘
       ↓
  "short" / "open" / "mousebite" ...
```

At inference, the input to the decoder is a **token sequence** that looks like:

```
[image tokens | prompt text tokens | → answer token position]
```

The model processes this entire sequence left-to-right. At the final prompt token position — the `→` slot — the model is "about to speak." Everything the model has computed about the image, the task, and its own knowledge is accumulated at this one position. That is where we read.

---

## 2. What a vector actually is here

Every token at every layer is represented as a **vector** — a list of numbers of length D (in Qwen2.5-VL-3B, D = 2048).

```
h = [0.31, -1.22, 0.04, 0.87, ..., -0.19]   # 2048 numbers
```

This vector is not random noise. Each dimension has learned to encode some property of the input during pretraining — things like "this looks like a crack", "the model is uncertain", "this class was seen before." You can't read individual dimensions like labels, but **linear structure is there** — meaning a well-chosen weighted sum of these numbers can separate concepts.

At layer ℓ, for the final prompt token position, we write this vector as:

```
h_ℓ ∈ R^2048
```

We cache h_ℓ for every layer ℓ = 0, 1, ..., 35 for every input patch.

---

## 3. The residual stream — why this specific vector

A transformer decoder is built as:

```
h_0  →  layer_1  →  h_1  →  layer_2  →  h_2  →  ...  →  h_35  →  output
```

Each layer does not replace the vector — it **adds** to it:

```
h_{ℓ+1} = h_ℓ + Attention(h_ℓ) + FFN(h_ℓ)
```

This additive structure is called the **residual stream**. It means:
- h_0 is the raw embedding of the token
- h_35 is h_0 plus everything every layer contributed
- Any probe on h_ℓ is reading the accumulated knowledge up to layer ℓ

This is why we cache every layer — to find *where in the network* the failure signal first becomes readable.

---

## 4. What a hook is, concretely

A **forward hook** in PyTorch is a callback function you attach to a layer. It runs automatically every time that layer runs a forward pass. Crucially, it does not change the computation — it just copies the output vector before the model moves on.

```python
activations = {}

def hook_fn(module, input, output):
    # output is h_ℓ for this layer, shape: [batch, seq_len, 2048]
    # we grab the final prompt token position: index -1
    activations[layer_idx] = output[:, -1, :].detach().cpu()

layer.register_forward_hook(hook_fn)
```

When the model runs `model(inputs)`, it computes normally. The hook fires at layer ℓ, copies h_ℓ at position -1 into `activations[ℓ]`, and the model continues unchanged.

**Nothing is modified. The model never knows the hook is there.**

So for one PCB patch, you get:

```
activations = {
    0:  h_0   ∈ R^2048,   # after layer 0
    1:  h_1   ∈ R^2048,   # after layer 1
    ...
    35: h_35  ∈ R^2048,   # after layer 35  ← most informative
}
```

---

## 5. Confidence scores — what they are mathematically

After the decoder produces h_35, a final linear layer (the "language model head") maps it to a score over the entire vocabulary (50,000+ tokens):

```
logits = W_lm @ h_35 + b       # shape: [vocab_size]
```

We restrict to only the 7 class name tokens. So:

```
logits_restricted = logits[[idx_open, idx_short, idx_mousebite, ...]]   # shape: [7]
softmax_probs = softmax(logits_restricted)   # shape: [7], sums to 1
```

The **softmax confidence score** is simply `max(softmax_probs)` — the probability the model assigned to its own top answer.

**The problem:** This number comes entirely from h_35 projected through W_lm. If W_lm has learned to be overconfident (which it has, during pretraining on internet text), the softmax score is poorly calibrated. A corrupted PCB patch might still get softmax = 0.94, even though the model is wrong.

The probe reads h_35 **directly**, bypassing W_lm entirely. It is therefore not subject to W_lm's miscalibration.

---

## 6. The probe — what it is mathematically

A linear probe is just logistic regression applied to h_ℓ:

```
p = σ(w^T h_ℓ + b)
```

Breaking this down:
- `h_ℓ ∈ R^2048` — the activation vector (2048 numbers)
- `w ∈ R^2048` — the probe's learned weight vector (2048 numbers)
- `w^T h_ℓ` — dot product: one scalar, a weighted sum of all 2048 dimensions
- `b` — scalar bias
- `σ(·)` — sigmoid: squashes the scalar into [0, 1]
- `p` — the probe's probability that the model is correct (for Probe-Correct)

Training the probe means finding w and b such that p ≈ 1 when the model answered correctly, and p ≈ 0 when it was wrong. Only w and b are learned — 2049 parameters total. The VLM's 3 billion parameters are never touched.

**The key claim:** w learns to read a direction in the 2048-dimensional activation space that correlates with correctness. This direction exists in h_ℓ even when the output token is wrong — because the residual stream encodes richer information than what W_lm projects out.

---

## 7. The three probes concretely

| Probe | Input | Output | What it learns |
|-------|-------|--------|----------------|
| **Probe-Correct** | h_ℓ of a patch | p(model is correct) | A direction in activation space that separates correct from incorrect answers |
| **Probe-OOD** | h_ℓ of a patch | p(input is corrupted) | A direction that separates clean from corrupted inputs — even when the model's output confidence doesn't change |
| **Probe-Defect** | h_ℓ of a patch | p(class=c) for c in 7 classes | The true defect class, directly from activations — multiclass logistic regression |

For Probe-Defect the formula becomes:

```
p(class=c) = softmax(W h_ℓ + b)[c]     # W ∈ R^{7 × 2048}, b ∈ R^7
```

This asks: "if we ignore W_lm entirely and read h_ℓ directly, what class does the activation vector most resemble?"

---

## 8. Verbalization failure vs. perception failure — the exact distinction

Let's define things precisely for a single wrong prediction on patch x:

```
ŷ = model's verbalized answer (wrong)     e.g. "short"
y = true label                             e.g. "open"

ŷ_probe = Probe-Defect's top-1 prediction from h_ℓ
```

Now:

**Verbalization failure** — the correct class IS encoded in the activations, the model just didn't say it:

```
Probe-Defect top-1 == y  (correct class recoverable from h_ℓ)
  AND
verbalized answer ŷ ≠ y  (model said the wrong thing)
```

Interpretation: h_ℓ contains a direction pointing toward "open." W_lm failed to project it out correctly. The knowledge was there, it just didn't surface in the output token. The problem is in the final output layer, not in the visual understanding.

**Perception failure** — the correct class is NOT in the activations at all:

```
Probe-Defect top-1 ≠ y  (correct class not recoverable from h_ℓ)
  AND
verbalized answer ŷ ≠ y  (model also said the wrong thing)
```

Interpretation: the model genuinely did not encode "open" anywhere. The visual feature was either not detected by the vision encoder, or it was lost/overwritten during the decoder layers. The problem is upstream, in perception itself.

**Your experiment result:**
- 79.3% of all errors = verbalization failures (probe accuracy 77.8%, verbalized accuracy 17.3%)
- This ~60-point gap means: the information was sitting in h_35, W_lm just couldn't surface it
- After LoRA fine-tuning: the gap collapses to ~0, and the 82% of remaining errors flip to perception failures — meaning fine-tuning fixed the verbalization pathway, exposing the smaller genuine perception bottleneck

---

## 9. The ~60-point gap — what it means numerically

```
Probe-Defect accuracy on wrong predictions:   77.8%
Verbalized accuracy on wrong predictions:     17.3%
                                              ------
Gap:                                          60.5pp
```

Reading this: take the set of all patches the model answered incorrectly. On those same patches, feed h_35 into the probe. The probe recovers the correct class 77.8% of the time. The model verbalized the correct class only 17.3% of the time (essentially random for 7 classes).

The activation vector "knew" the answer in 77.8% of failure cases. The output layer discarded that information.

This is why probes beat softmax: **softmax reads through W_lm, which is broken. Probes bypass it entirely.**

---

## 10. AUROC — what it actually measures

AUROC is the probability that, given one correct prediction and one incorrect prediction chosen at random, your confidence signal ranks the correct one higher.

```
AUROC = P(score(correct example) > score(incorrect example))
```

- AUROC = 0.5 → random, useless
- AUROC = 1.0 → perfect separation
- Probe-Correct: 0.872 → 87.2% of the time, the probe ranks a correct answer higher than a wrong one
- Softmax baseline: 0.653 → only 65.3% of the time

The gap (0.872 - 0.653 = 0.220) is large. In failure-prediction literature, anything above 0.80 is considered strong.

---

## Quick reference — term lookup

| Term | What it is concretely |
|------|-----------------------|
| `h_ℓ` | A vector of 2048 numbers from layer ℓ at the final prompt token position |
| Residual stream | The sequence h_0 → h_1 → ... → h_35, each = previous + what the layer added |
| Forward hook | A read-only callback that copies h_ℓ without changing the model's computation |
| Activation | h_ℓ for a specific layer, patch, and token position — what the hook collects |
| Softmax confidence | max(softmax(W_lm @ h_35)) restricted to 7 class tokens |
| Linear probe | Logistic regression on h_ℓ: p = σ(w^T h_ℓ + b), only w and b are trained |
| Probe-Correct | Probe predicting P(model is correct) from h_ℓ |
| Probe-Defect | Probe predicting true defect class from h_ℓ, bypassing W_lm |
| Verbalization failure | Probe-Defect recovers true class from h_ℓ, but model's output token was wrong |
| Perception failure | Neither probe nor model can recover the true class — it was never encoded |
| AUROC | P(probe scores a correct example higher than a wrong one), 0.5 = random, 1.0 = perfect |