import torch
import torch.nn.functional as F
from config import VAEConfig


def reconstruction_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over non-padding token positions."""
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        labels.view(-1),
        ignore_index=-100,
        reduction="mean",
    )


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor, free_bits: float = 0.5) -> torch.Tensor:
    """
    KL( q(z|x) || N(0,I) ) with free-bits constraint.

    Free bits: clamp per-dimension KL to a minimum before aggregating.
    Prevents posterior collapse by ensuring the encoder always uses the latent.
    free_bits=0.5 nats ≈ each dim must encode at least 0.5 nats of information.
    """
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())  # [B, D]
    kl_per_dim = kl_per_dim.clamp(min=free_bits)
    return kl_per_dim.mean()


def get_kl_weight(step: int, config: VAEConfig) -> float:
    """
    Linear KL annealing: β rises from 0 → kl_weight_max over training steps.
    Starting from 0 lets the model learn reconstruction before the KL term
    forces structure onto the latent space.
    """
    if step <= config.kl_annealing_start:
        return 0.0
    if step >= config.kl_annealing_end:
        return config.kl_weight_max
    progress = (step - config.kl_annealing_start) / (
        config.kl_annealing_end - config.kl_annealing_start
    )
    return config.kl_weight_max * progress


def elbo_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_weight: float,
    free_bits: float,
) -> tuple[torch.Tensor, float, float]:
    """
    Evidence Lower BOund (ELBO) = reconstruction_loss + β * KL.
    Returns (total_loss, recon_scalar, kl_scalar).
    """
    recon = reconstruction_loss(logits, labels)
    kl = kl_divergence(mu, logvar, free_bits)
    total = recon + kl_weight * kl
    return total, recon.item(), kl.item()
