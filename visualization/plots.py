"""Visualization utilities for exploring the NL-VAE latent space."""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import torch
from tqdm import tqdm

from config import VAEConfig
from model.vae import NLVAE


# ──────────────────────────────────────────────
# Latent space UMAP
# ──────────────────────────────────────────────

def collect_latents(
    model: NLVAE,
    dataloader,
    config: VAEConfig,
    n_samples: int = 2000,
) -> tuple[np.ndarray, list[int]]:
    """Encode batches and collect (latent vectors, sequence lengths)."""
    device = config.get_device()
    model.eval()
    zs, lengths = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Encoding latents"):
            if len(zs) * dataloader.batch_size >= n_samples:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            z = model.encode(input_ids, attention_mask)
            zs.append(z.cpu().numpy())
            lengths.extend(attention_mask.sum(dim=1).cpu().tolist())
    zs_arr = np.concatenate(zs, axis=0)[:n_samples]
    lengths_arr = lengths[:n_samples]
    return zs_arr, lengths_arr


def plot_latent_space(
    model: NLVAE,
    dataloader,
    config: VAEConfig,
    n_samples: int = 2000,
    save_path: str = "outputs/latent_space_umap.png",
):
    """
    2-D UMAP projection of the latent space, colored by sequence length.
    Points clustered together encode semantically similar sentences.
    """
    try:
        import umap
    except ImportError:
        print("umap-learn not installed. Run: pip install umap-learn")
        return

    zs, lengths = collect_latents(model, dataloader, config, n_samples)

    reducer = umap.UMAP(n_components=2, random_state=42, min_dist=0.1, n_neighbors=15)
    z_2d = reducer.fit_transform(zs)

    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(z_2d[:, 0], z_2d[:, 1], c=lengths, cmap="viridis", alpha=0.5, s=4)
    plt.colorbar(sc, ax=ax, label="Sequence length (tokens)")
    ax.set_title(f"NL-VAE Latent Space — UMAP projection ({len(zs)} samples)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved → {save_path}")


# ──────────────────────────────────────────────
# Training curves
# ──────────────────────────────────────────────

def plot_training_curves(
    log_path: str = "outputs/training_log.json",
    save_path: str = "outputs/training_curves.png",
):
    """
    Plot loss components and KL annealing schedule side-by-side.
    Shows how β warmup prevents posterior collapse.
    """
    with open(log_path) as f:
        log = json.load(f)

    steps = [e["step"] for e in log]
    losses = [e["loss"] for e in log]
    recons = [e["recon"] for e in log]
    kls = [e["kl"] for e in log]
    kl_per_dims = [e["kl_per_dim"] for e in log]
    betas = [e["kl_weight"] for e in log]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    axes[0, 0].plot(steps, losses, label="Total ELBO loss")
    axes[0, 0].set_title("Total Loss")
    axes[0, 0].set_xlabel("Step")

    axes[0, 1].plot(steps, recons, color="steelblue", label="Reconstruction CE")
    axes[0, 1].set_title("Reconstruction Loss (Cross-Entropy)")
    axes[0, 1].set_xlabel("Step")

    axes[1, 0].plot(steps, kls, color="tomato", label="KL divergence")
    axes[1, 0].set_title("KL Divergence")
    axes[1, 0].set_xlabel("Step")

    ax_kl = axes[1, 0].twinx()
    ax_kl.plot(steps, betas, color="gray", linestyle="--", alpha=0.6, label="β (KL weight)")
    ax_kl.set_ylabel("β")

    axes[1, 1].plot(steps, kl_per_dims, color="purple")
    axes[1, 1].axhline(0.5, color="red", linestyle="--", alpha=0.6, label="free_bits threshold")
    axes[1, 1].set_title("KL per Latent Dimension\n(target: 0.5–3.0 nats)")
    axes[1, 1].set_xlabel("Step")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)

    fig.suptitle("NL-VAE Training Curves", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved → {save_path}")


# ──────────────────────────────────────────────
# Interpolation visualization
# ──────────────────────────────────────────────

def plot_interpolation(
    results: list[tuple[float, str]],
    text_a: str,
    text_b: str,
    save_path: str = "outputs/interpolation.png",
):
    """Render the interpolation path as a formatted text figure."""
    fig, ax = plt.subplots(figsize=(12, len(results) * 0.6 + 2))
    ax.axis("off")

    ax.text(0.5, 1.0, f'From: "{text_a}"', ha="center", va="top",
            fontsize=9, style="italic", color="steelblue",
            transform=ax.transAxes)
    ax.text(0.5, 0.96, f'To:   "{text_b}"', ha="center", va="top",
            fontsize=9, style="italic", color="tomato",
            transform=ax.transAxes)

    colors = plt.cm.RdBu(np.linspace(0.1, 0.9, len(results)))
    for i, (alpha, text) in enumerate(results):
        y = 0.88 - i * (0.80 / len(results))
        ax.text(0.05, y, f"α={alpha:.2f}", fontsize=8, color="gray",
                transform=ax.transAxes, va="top")
        ax.text(0.15, y, text, fontsize=8, color=colors[i],
                transform=ax.transAxes, va="top", wrap=True)

    plt.title("Latent Space Interpolation (slerp)", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")
