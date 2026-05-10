from __future__ import annotations
import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration
from config import VAEConfig


class VAEDecoder(nn.Module):
    def __init__(self, config: VAEConfig):
        super().__init__()
        full_t5 = T5ForConditionalGeneration.from_pretrained(config.model_name)
        self.t5_decoder = full_t5.decoder
        self.lm_head = full_t5.lm_head  # Linear(d_model → vocab), weight-tied to embedding
        d_model = full_t5.config.d_model  # 512 for T5-small
        self.latent_proj = nn.Linear(config.latent_dim, d_model)
        self.d_model = d_model

    def forward(
        self,
        z: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seq_len = decoder_input_ids.size(1)
        # Project latent and broadcast to all decoder positions as cross-attention memory.
        # Every decoder layer cross-attends to this constant-valued memory — intentionally
        # weaker than diverse encoder states to prevent the decoder ignoring z.
        memory = self.latent_proj(z).unsqueeze(1).expand(-1, seq_len, -1)  # [B, S, D]

        decoder_out = self.t5_decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=memory,
        )
        logits = self.lm_head(decoder_out.last_hidden_state)  # [B, S, vocab]
        return logits
