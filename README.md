# Natural Language Autoencoder

**Backbone:** T5-small &nbsp;|&nbsp; **Latent dim:** 128 &nbsp;|&nbsp; **Dataset:** WikiText-2 &nbsp;|&nbsp; **New params:** ~2.5M

Variational autoencoder (VAE) for natural language built on a frozen T5-small backbone. Text is compressed into a 128-dimensional continuous latent space via a reparameterized bottleneck, then reconstructed by a T5 decoder attending to that latent as a constant memory vector. The continuous latent space supports semantic similarity measurement, round-trip reconstruction, smooth latent interpolation via spherical linear interpolation (slerp), and unconditional generation by sampling from the prior.

---

## Contents

- [Architecture](#architecture)
- [Training Objective](#training-objective)
- [Dataset](#dataset)
- [Hyperparameters](#hyperparameters)
- [Inference Capabilities](#inference-capabilities)
- [Validation Metrics](#validation-metrics)
- [Quickstart](#quickstart)
- [Project Layout](#project-layout)
- [Design Rationale](#design-rationale)
- [Limitations and Future Work](#limitations-and-future-work)

---

## Architecture

```
Input text
    │
    ▼
T5-small Encoder (frozen, 60M params)
    │  hidden states: [B, L, 512]
    ▼
Masked Mean Pool  ←  attention_mask
    │  pooled: [B, 512]
    ├──── fc_mu     Linear(512 → 128)  ──────────► μ         [B, 128]
    └──── fc_logvar Linear(512 → 128)  ──────────► log σ²    [B, 128]
                                                       │
                                          Reparameterization
                                          z = μ + ε·σ  (train)
                                          z = μ        (eval)
                                                       │
                                          Linear(128 → 512)
                                                       │
                                          Broadcast to [B, L, 512]
                                          (constant cross-attention memory)
                                                       │
                                    T5-small Decoder (frozen*)
                                                       │
                                          Shared LM Head
                                                       │
                                                    logits
```

\* T5 decoder receives a differential learning rate (5e-5 vs 3e-4 for new layers); its pretrained weights are updated slowly to preserve semantic knowledge.

### Parameter Budget

| Component | Parameters | Trainable |
|---|---|---|
| T5-small encoder | ~60M | No (frozen) |
| T5-small decoder | ~60M | Yes (lr=5e-5) |
| Shared LM head (weight-tied) | ~65M | Yes (lr=5e-5) |
| FC heads (μ, log σ²) | ~131K | Yes (lr=3e-4) |
| Projection Linear(128→512) | ~66K | Yes (lr=3e-4) |
| **Total** | **~252M** | **~2.5M new** |

The vast majority of parameters are frozen or fine-tuned slowly. Only the bottleneck layers are trained from scratch.

---

## Training Objective

### Evidence Lower Bound (ELBO)

```
L(θ, φ; x) = L_recon + β(t) · L_KL

L_recon = CrossEntropy(logits, labels)    [non-padding tokens only]

L_KL    = -0.5 · Σ_d [ 1 + log σ²_d - μ²_d - exp(log σ²_d) ]
          where each per-dimension KL is clamped:
          KL_d = max(KL_d, λ),  λ = 0.5 nats   [free bits]
```

`L_recon` measures how well the decoder reconstructs the input token sequence from z. `L_KL` measures the KL divergence between the approximate posterior q(z|x) = N(μ, σ²I) and the isotropic Gaussian prior p(z) = N(0, I).

### KL Annealing

β(t) ramps linearly from 0 to 1 over the first 10,000 training steps:

```
β(t) = min(t / kl_annealing_end, kl_weight_max)
     = min(t / 10000, 1.0)
```

Starting with β=0 lets the model learn good reconstructions before the KL penalty forces the posterior toward the prior. Without annealing, the encoder tends to collapse early — setting μ≈0, σ≈1 everywhere and ignoring the input.

### Free Bits

Per-dimension KL is clamped to a minimum of λ=0.5 nats before summing. This ensures every latent dimension carries at least 0.5 nats of information about the input, preventing dead dimensions (where the encoder learns to match the prior exactly for that dimension, rendering it useless).

### Optimizer

AdamW with differential learning rates and linear warmup-then-decay schedule:

| Parameter group | Learning rate | Weight decay |
|---|---|---|
| New layers (FC heads, projection) | 3e-4 | 0.01 |
| Pretrained T5 (encoder + decoder) | 5e-5 | 0.01 |

- Warmup: 500 steps (linear 0 → LR)
- Decay: linear from LR → ~0 over remaining steps (capped at max_steps=50,000)
- Gradient clipping: max norm 1.0

### Posterior Collapse Detection

The trainer tracks `kl_per_dim = L_KL / latent_dim` every 100 steps. After the annealing warmup completes (step > kl_annealing_end), a warning is emitted if `kl_per_dim < 0.1` nats, indicating the encoder is not using the latent space effectively.

---

## Dataset

**Source:** `wikitext / wikitext-2-raw-v1` via HuggingFace `datasets`

**Splits used:** `train`, `validation`

### Preprocessing Pipeline

1. **Filter** — drop empty lines; drop section headers (lines beginning with `=`); keep lines with ≥20 characters
2. **Tokenize** — T5Tokenizer, `max_length=64`, `padding="max_length"`, `truncation=True`
3. **Decoder input** — shift-right: prepend pad token, drop last token (standard T5 teacher-forcing format)
4. **Labels** — clone of `input_ids`; padding positions set to `-100` (ignored by CrossEntropy)

WikiText-2 consists of English Wikipedia articles. Its encyclopedic register means the model is trained on well-formed, factual prose — not dialogue, code, or social media text.

---

## Hyperparameters

Full configuration from `config.py`:

| Parameter | Value | Description |
|---|---|---|
| `model_name` | `google/t5-small` | HuggingFace backbone |
| `latent_dim` | 128 | Dimensionality of z |
| `max_length` | 64 | Max token sequence length |
| `batch_size` | 32 | Training batch size |
| `learning_rate` | 3e-4 | LR for new layers |
| `t5_learning_rate` | 5e-5 | LR for pretrained T5 |
| `weight_decay` | 0.01 | AdamW weight decay |
| `num_epochs` | 20 | Maximum training epochs |
| `max_steps` | 50,000 | Hard step cap |
| `warmup_steps` | 500 | LR warmup duration |
| `kl_annealing_end` | 10,000 | Step at which β reaches 1.0 |
| `kl_weight_max` | 1.0 | Maximum β |
| `free_bits` | 0.5 | Min KL per latent dim (nats) |
| `grad_clip` | 1.0 | Gradient clipping max norm |
| `save_every_n_steps` | 1,000 | Checkpoint frequency |
| `log_every_n_steps` | 100 | Metrics logging frequency |
| `early_stopping_patience` | 3 | Epochs without val improvement |
| `dataset_name` | `wikitext` | HuggingFace dataset name |
| `dataset_config` | `wikitext-2-raw-v1` | Dataset configuration |
| `num_workers` | 0 | DataLoader workers (set 4 on GPU) |

---

## Inference Capabilities

All inference functions live in `inference/utils.py`. The model runs deterministically at eval time (z = μ, no sampling noise).

### `encode_text(text) → np.ndarray[128]`

Tokenizes input, passes through the encoder, returns μ as a 128-d float32 numpy vector. Inputs exceeding `max_length=64` tokens are truncated with a warning.

### `reconstruct(text) → str`

Full round-trip: encode → z → decode. Tests how much information survives the 128-d bottleneck.

### `decode_from_z(z) → str`

Greedy autoregressive decoding from a latent vector. Applies a repetition penalty (divides logits of already-generated tokens) to reduce looping. Returns `[INCOMPLETE]` if EOS is not reached within 64 tokens.

### `interpolate(text_a, text_b, steps=10) → list[tuple[float, str]]`

Encodes both texts, then performs **spherical linear interpolation (slerp)** between z_a and z_b, decoding each intermediate point. Returns a list of (α, decoded_text) pairs for α ∈ [0, 1].

Slerp formula:

```
slerp(z_a, z_b, α) = sin((1-α)·Ω)/sin(Ω) · z_a  +  sin(α·Ω)/sin(Ω) · z_b
where Ω = arccos(z_a · z_b / (‖z_a‖ · ‖z_b‖))
```

Edge cases handled: near-parallel vectors (fallback to linear interpolation), antipodal vectors (small random perturbation to avoid the origin).

### `sample_from_prior(n=1, temp=1.0) → list[str]`

Samples z ~ N(0, T²·I) where T is temperature, then decodes each sample. Temperature T<1 produces conservative samples close to the prior mean; T>1 produces more diverse but less coherent outputs. Capped at T=2.0 (beyond that, z falls outside the training distribution).

---

## Validation Metrics

Computed at the end of each epoch with β=1.0 (full KL weight, no annealing):

| Metric | Description |
|---|---|
| `val_loss` | ELBO = val_recon + val_kl |
| `val_recon` | Cross-entropy reconstruction loss |
| `val_kl` | KL divergence (with free bits applied) |
| `val_perplexity` | exp(val_recon), clipped at 100 |
| `val_token_acc` | Fraction of non-padding tokens predicted correctly |

`val_perplexity` and `val_token_acc` measure reconstruction fidelity independently of the KL term, making them useful for tracking how well the decoder recovers the input after the bottleneck.

Early stopping monitors `val_loss` with patience=3 epochs. Best checkpoint saved to `checkpoints/best_epoch_N.pt`.

---

## Quickstart

### Requirements

```bash
pip install -r requirements.txt
```

Key dependencies: `torch==2.3.1`, `transformers==4.44.2`, `datasets==2.21.0`, `umap-learn==0.5.6`

Device auto-detected in order: CUDA → MPS → CPU.

### Train

```bash
python train.py \
  --model_name google/t5-small \
  --latent_dim 128 \
  --batch_size 32 \
  --num_epochs 20 \
  --max_steps 50000 \
  --kl_annealing_end 10000 \
  --free_bits 0.5
```

Outputs:
- `checkpoints/best_epoch_N.pt` — best validation loss checkpoint (full state: weights, optimizer, scheduler, RNG)
- `checkpoints/step_XXXX.pt` — periodic saves every 1,000 steps (resumable)
- `outputs/training_log.json` — metrics logged every 100 steps

### Demo

```bash
python demo.py --checkpoint checkpoints/best_epoch_N.pt
```

Runs all four capabilities (cosine similarity, reconstruction, interpolation, prior sampling) on default text pairs.

Custom texts:

```bash
python demo.py --checkpoint checkpoints/best_epoch_N.pt \
  --text_a "Scientists discovered a new species of deep-sea fish." \
  --text_b "The stock market fell sharply on Tuesday."
```

### Notebook

```bash
jupyter notebook notebooks/01_nl_vae_walkthrough.ipynb
```

Step-by-step walkthrough of architecture, training, and inference.

---

## Project Layout

```
config.py                   VAEConfig dataclass — all hyperparameters
train.py                    Training entry point; parses args, builds trainer
demo.py                     Inference demo; runs four capability checks

model/
  vae.py                    NLVAE: top-level model combining encoder + decoder
  encoder.py                VAEEncoder: T5 encoder + masked mean pool + FC heads
  decoder.py                VAEDecoder: projection + T5 decoder + LM head

training/
  trainer.py                Training loop, validation, checkpointing, early stopping
  loss.py                   ELBO loss: CrossEntropy recon + KL with free bits + annealing

data/
  dataset.py                WikiText-2 loading, filtering, tokenization, DataLoader

inference/
  utils.py                  encode_text, decode_from_z, reconstruct, interpolate, sample_from_prior

visualization/
  plots.py                  UMAP latent space, training curves, interpolation visualization

notebooks/
  01_nl_vae_walkthrough.ipynb   Educational walkthrough

checkpoints/                Saved model states (created at runtime)
outputs/                    Training logs and plots (created at runtime)
```

---

## Design Rationale

### Frozen encoder backbone

T5-small's encoder already maps text into rich 512-d contextual representations. Freezing it means the 128-d bottleneck learns to compress those representations rather than learning to read text from scratch. This reduces trainable parameters from ~252M to ~2.5M and significantly shortens training time.

### Constant cross-attention memory

A standard seq2seq model feeds diverse, position-varying encoder hidden states as cross-attention keys/values. Here, the projected latent vector z is broadcast to a constant sequence — every decoder position attends to the same memory. This is intentionally weaker than diverse encoder states. If the decoder could attend to rich, position-varying context, it would ignore z and route around the bottleneck. The constant memory forces the decoder to depend on z for all content generation.

### Slerp over lerp for interpolation

Linear interpolation between two high-dimensional vectors cuts through the interior of the space, producing points with smaller norms than either endpoint. Since the model is trained with z drawn from a Gaussian (concentrating near a hypersphere in high dimensions), linear interpolation can land in low-density regions. Slerp follows the geodesic on the hypersphere, keeping intermediate points at similar norms and therefore within the training distribution.

### Free bits regularization

Without free bits, the KL term drives some latent dimensions to exactly match the prior (KL_d → 0). Those dimensions carry no information about the input and are effectively dead — wasted capacity. The free bits constraint (λ=0.5 nats) sets a per-dimension floor: if a dimension's KL falls below 0.5, it does not contribute to the gradient of L_KL for that dimension, removing pressure to collapse it further. This encourages all 128 dimensions to remain active.

### KL annealing schedule

Early in training, the reconstruction objective dominates (β≈0). The decoder learns to attend to z for reconstruction before the KL term forces the posterior toward the prior. If full KL pressure is applied from step 0, the encoder often collapses immediately — the easiest way to minimize KL is to output a prior-matched posterior and ignore the input, leaving reconstruction to rely on the decoder's language model prior rather than z.

---

## Limitations and Future Work

**Current limitations:**

- **Greedy decoding only.** No beam search, top-k, or nucleus sampling. Greedy decoding tends to produce repetitive text, especially when z is far from training-data-typical points. The repetition penalty partially mitigates this.
- **Short sequences.** Max length is 64 tokens. Longer inputs are truncated. The model cannot represent long-range structure.
- **Single domain.** Trained exclusively on WikiText-2 (encyclopedic English). Transfer to other registers (dialogue, code, social media) is untested.
- **No quantitative evaluation.** `sacrebleu` is installed but not wired into the evaluation loop. BLEU, BERTScore, and semantic similarity benchmarks are not reported.
- **Fixed isotropic prior.** p(z) = N(0, I) is assumed, not learned. A flow-based or mixture prior could better match the true aggregate posterior.
- **No disentanglement.** Latent dimensions are not explicitly encouraged to be independent or semantically interpretable.

**Possible extensions:**

- **β-VAE:** increase β > 1 to encourage disentanglement at the cost of reconstruction quality
- **VQ-VAE:** replace the continuous bottleneck with a discrete codebook for lossless round-trips and compatibility with discrete generation models
- **Conditional generation:** condition the decoder on a class label (topic, sentiment) alongside z
- **Learned prior:** replace the isotropic Gaussian with a normalizing flow to better model the aggregate posterior
- **Improved decoding:** beam search or nucleus sampling to reduce repetition and improve text quality
- **Longer contexts:** replace mean pooling with a learned compression token or use a hierarchical encoder for documents
