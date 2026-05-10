"""
Four core inference capabilities of the NL-VAE:

  encode_text       — compress text to a 128-d latent vector
  decode_from_z     — generate text from an arbitrary latent vector
  reconstruct       — encode then decode (round-trip test)
  interpolate       — slerp between two sentence embeddings
  sample_from_prior — sample z ~ N(0,I) and decode
"""

from __future__ import annotations
import warnings
import numpy as np
import torch
from transformers import T5Tokenizer

from config import VAEConfig
from model.vae import NLVAE


def _to_tensor(text: str, tokenizer: T5Tokenizer, config: VAEConfig, device: torch.device):
    enc = tokenizer(
        text,
        max_length=config.max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def encode_text(
    text: str,
    model: NLVAE,
    tokenizer: T5Tokenizer,
    config: VAEConfig,
) -> np.ndarray:
    """Encode text to a 128-d numpy vector (the latent mean μ)."""
    device = next(model.parameters()).device
    # warn when input will be silently truncated — caller may not realise meaning is lost
    token_len = len(tokenizer.encode(text))
    if token_len > config.max_length:
        warnings.warn(
            f"Input is {token_len} tokens but max_length={config.max_length}. "
            f"{token_len - config.max_length} tokens will be truncated — "
            "the embedding represents only the first portion of the text.",
            stacklevel=2,
        )
    model.eval()
    input_ids, attention_mask = _to_tensor(text, tokenizer, config, device)
    with torch.no_grad():
        z = model.encode(input_ids, attention_mask)
    return z.squeeze(0).cpu().numpy()


def decode_from_z(
    z: np.ndarray | torch.Tensor,
    model: NLVAE,
    tokenizer: T5Tokenizer,
    config: VAEConfig,
    max_new_tokens: int = 64,
) -> str:
    """Generate text from a latent vector (numpy array or tensor)."""
    device = config.get_device()
    if isinstance(z, np.ndarray):
        z = torch.tensor(z, dtype=torch.float32)
    z = z.unsqueeze(0).to(device) if z.dim() == 1 else z.to(device)
    results = model.decode_greedy(z, tokenizer, max_new_tokens)
    return results[0]


def reconstruct(
    text: str,
    model: NLVAE,
    tokenizer: T5Tokenizer,
    config: VAEConfig,
) -> str:
    """Encode then decode — measures how much information survives the bottleneck."""
    z = encode_text(text, model, tokenizer, config)
    return decode_from_z(z, model, tokenizer, config)


def _slerp(z_a: np.ndarray, z_b: np.ndarray, t: float) -> np.ndarray:
    """
    Spherical linear interpolation on the latent hypersphere.

    Edge cases handled:
    - Nearly parallel (dot ≈ +1): falls back to linear — safe, same direction.
    - Nearly antipodal (dot ≈ -1): path would pass through the origin (outside
      training distribution). We perturb z_b slightly off the antipode so the
      path curves around rather than through zero.
    """
    norm_a = np.linalg.norm(z_a)
    norm_b = np.linalg.norm(z_b)
    unit_a = z_a / (norm_a + 1e-9)
    unit_b = z_b / (norm_b + 1e-9)
    dot = float(np.clip(np.dot(unit_a, unit_b), -1.0, 1.0))

    # antipodal case: perturb unit_b slightly to avoid passing through origin
    if dot < -0.9999:
        perturb = np.random.randn(unit_b.shape[0]) * 1e-4
        unit_b = unit_b + perturb
        unit_b = unit_b / (np.linalg.norm(unit_b) + 1e-9)
        dot = float(np.clip(np.dot(unit_a, unit_b), -1.0, 1.0))

    omega = np.arccos(dot)
    sin_omega = np.sin(omega)

    if sin_omega < 1e-8:
        # nearly parallel — linear interpolation is accurate
        interp_unit = (1.0 - t) * unit_a + t * unit_b
    else:
        interp_unit = (np.sin((1.0 - t) * omega) / sin_omega) * unit_a + \
                      (np.sin(t * omega) / sin_omega) * unit_b

    interp_norm = (1.0 - t) * norm_a + t * norm_b
    return interp_unit * interp_norm


def interpolate(
    text_a: str,
    text_b: str,
    model: NLVAE,
    tokenizer: T5Tokenizer,
    config: VAEConfig,
    steps: int = 10,
) -> list[tuple[float, str]]:
    """
    Smooth semantic interpolation between two sentences.

    Returns list of (alpha, generated_text) for alpha in [0, 1].
    alpha=0 → text_a side, alpha=1 → text_b side.

    VAE party trick: intermediate alpha values produce text that blends both meanings.
    A regular (non-VAE) autoencoder would produce nonsense in-between because the
    latent space is not regularized to be smooth/continuous.
    """
    z_a = encode_text(text_a, model, tokenizer, config)
    z_b = encode_text(text_b, model, tokenizer, config)
    results = []
    for alpha in np.linspace(0.0, 1.0, steps):
        z_interp = _slerp(z_a, z_b, float(alpha))
        text = decode_from_z(z_interp, model, tokenizer, config)
        results.append((float(alpha), text))
    return results


_MAX_TEMPERATURE = 2.0


def sample_from_prior(
    model: NLVAE,
    tokenizer: T5Tokenizer,
    config: VAEConfig,
    n_samples: int = 1,
    temperature: float = 1.0,
) -> list[str]:
    """
    Unconditional generation: sample z ~ N(0, temperature²·I) and decode.

    temperature < 1 → conservative, high-probability text
    temperature = 1 → standard normal prior
    temperature > 1 → diverse, sometimes incoherent text
    temperature > 2.0 is capped — beyond that, z is far outside the training
    distribution and the decoder produces random token soup.
    """
    if temperature > _MAX_TEMPERATURE:
        warnings.warn(
            f"temperature={temperature} capped to {_MAX_TEMPERATURE}. "
            "Values beyond 2.0 place z far outside the training distribution.",
            stacklevel=2,
        )
        temperature = _MAX_TEMPERATURE
    # use the device the model actually lives on, not config.get_device(),
    # so this works regardless of whether Trainer.to(device) was called
    model_device = next(model.parameters()).device
    z = torch.randn(n_samples, config.latent_dim, device=model_device) * temperature
    return model.decode_greedy(z, tokenizer)
