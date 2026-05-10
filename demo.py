"""
Quick demo of all four NL-VAE capabilities.
Requires a trained checkpoint: python train.py first.

Usage:
  python demo.py --checkpoint checkpoints/step_XXXX.pt
  python demo.py --checkpoint checkpoints/step_XXXX.pt --text_a "The cat sat on the mat." --text_b "A neural network learns representations."
"""

import argparse
import torch
from config import VAEConfig
from model.vae import NLVAE
from transformers import T5Tokenizer
from inference.utils import encode_text, decode_from_z, reconstruct, interpolate, sample_from_prior


def load_model(checkpoint_path: str):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config: VAEConfig = ckpt["config"]
    model = NLVAE(config)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tokenizer = T5Tokenizer.from_pretrained(config.model_name)
    return model, tokenizer, config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--text_a", default="Scientists discovered a new species of deep-sea fish.")
    p.add_argument("--text_b", default="The stock market fell sharply on Tuesday.")
    args = p.parse_args()

    model, tokenizer, config = load_model(args.checkpoint)
    print(f"Loaded model from {args.checkpoint}\n")

    # ── 1. Encode ────────────────────────────────────────────────────────────
    print("═" * 60)
    print("CAPABILITY 1: Semantic Embedding")
    print("═" * 60)
    z_a = encode_text(args.text_a, model, tokenizer, config)
    z_b = encode_text(args.text_b, model, tokenizer, config)
    import numpy as np
    cosine = np.dot(z_a, z_b) / (np.linalg.norm(z_a) * np.linalg.norm(z_b))
    print(f"  Text A: {args.text_a}")
    print(f"  Text B: {args.text_b}")
    print(f"  Latent shape: {z_a.shape}  (128-d vector)")
    print(f"  Cosine similarity: {cosine:.4f}\n")

    # ── 2. Reconstruct ───────────────────────────────────────────────────────
    print("═" * 60)
    print("CAPABILITY 2: Compression & Reconstruction")
    print("═" * 60)
    for text in [args.text_a, args.text_b]:
        recon = reconstruct(text, model, tokenizer, config)
        print(f"  Input:  {text}")
        print(f"  Output: {recon}\n")

    # ── 3. Interpolate ───────────────────────────────────────────────────────
    print("═" * 60)
    print("CAPABILITY 3: Latent Space Interpolation (slerp)")
    print("═" * 60)
    results = interpolate(args.text_a, args.text_b, model, tokenizer, config, steps=7)
    for alpha, text in results:
        print(f"  α={alpha:.2f}  →  {text}")
    print()

    # ── 4. Sample from prior ─────────────────────────────────────────────────
    print("═" * 60)
    print("CAPABILITY 4: Unconditional Generation (sample z ~ N(0,I))")
    print("═" * 60)
    for temp in [0.7, 1.0, 1.3]:
        samples = sample_from_prior(model, tokenizer, config, n_samples=3, temperature=temp)
        print(f"  temperature={temp}:")
        for s in samples:
            print(f"    • {s}")
    print()


if __name__ == "__main__":
    main()
