from __future__ import annotations
import torch
import torch.nn as nn
from config import VAEConfig
from .encoder import VAEEncoder
from .decoder import VAEDecoder


class NLVAE(nn.Module):
    """
    Natural Language Variational Autoencoder.

    Encoder: T5 → masked mean pool → (μ, log_σ²)
    Reparameterization: z = μ + ε·σ  (ε ~ N(0,I) during training)
    Decoder: z → constant cross-attention memory → T5 decoder → text

    At eval time reparameterize returns μ directly (deterministic).
    """

    def __init__(self, config: VAEConfig):
        super().__init__()
        self.config = config
        self.encoder = VAEEncoder(config)
        self.decoder = VAEDecoder(config)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu  # deterministic at eval — use mean

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        **kwargs,  # absorb any extra DataLoader keys
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(input_ids, attention_mask)
        z = self.reparameterize(mu, logvar)
        logits = self.decoder(z, decoder_input_ids)
        return logits, mu, logvar

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return deterministic latent mean (no noise)."""
        mu, _ = self.encoder(input_ids, attention_mask)
        return mu

    def decode_greedy(
        self,
        z: torch.Tensor,
        tokenizer,
        max_new_tokens: int = 64,
        repetition_penalty: float = 1.3,
    ) -> list[str]:
        """
        Autoregressively decode from latent vector(s).

        repetition_penalty > 1: divide logits of already-generated tokens,
        discouraging "the the the..." loops common with greedy decoding.
        Sequences that hit max_new_tokens without EOS are tagged [INCOMPLETE].
        """
        self.eval()
        # always run on the device the model lives on, regardless of where z came from
        model_device = next(self.parameters()).device
        z = z.to(model_device)
        batch_size = z.size(0)
        pad_id = tokenizer.pad_token_id
        eos_id = tokenizer.eos_token_id

        decoder_input_ids = torch.full((batch_size, 1), pad_id, dtype=torch.long, device=model_device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=z.device)

        with torch.no_grad():
            for _ in range(max_new_tokens):
                step_logits = self.decoder(z, decoder_input_ids)  # [B, S, V]
                next_logits = step_logits[:, -1, :].clone()       # [B, V]

                # apply repetition penalty to tokens already generated
                if repetition_penalty != 1.0 and decoder_input_ids.size(1) > 1:
                    generated = decoder_input_ids[:, 1:]  # skip leading pad
                    for b in range(batch_size):
                        for tok_id in generated[b].unique():
                            if tok_id.item() != pad_id:
                                next_logits[b, tok_id] /= repetition_penalty

                next_token = next_logits.argmax(dim=-1, keepdim=True)  # [B, 1]
                decoder_input_ids = torch.cat([decoder_input_ids, next_token], dim=1)
                finished |= (next_token.squeeze(-1) == eos_id)
                if finished.all():
                    break

        results = []
        for i in range(batch_size):
            tokens = decoder_input_ids[i, 1:].tolist()  # skip leading pad
            hit_eos = eos_id in tokens
            if hit_eos:
                tokens = tokens[: tokens.index(eos_id)]
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            if not hit_eos:
                text = text + " [INCOMPLETE]"
            results.append(text)
        return results
