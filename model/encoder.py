from __future__ import annotations
import torch
import torch.nn as nn
from transformers import T5EncoderModel
from config import VAEConfig


def masked_mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean pool encoder outputs, excluding padding positions."""
    mask = attention_mask.unsqueeze(-1).float()           # [B, S, 1]
    summed = (hidden_states * mask).sum(dim=1)            # [B, D]
    counts = mask.sum(dim=1).clamp(min=1e-9)              # [B, 1]
    return summed / counts                                 # [B, D]


class VAEEncoder(nn.Module):
    def __init__(self, config: VAEConfig):
        super().__init__()
        self.t5_encoder = T5EncoderModel.from_pretrained(config.model_name)
        d_model = self.t5_encoder.config.d_model  # 512 for T5-small
        self.fc_mu = nn.Linear(d_model, config.latent_dim)
        self.fc_logvar = nn.Linear(d_model, config.latent_dim)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.t5_encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = masked_mean_pool(outputs.last_hidden_state, attention_mask)
        mu = self.fc_mu(pooled)
        logvar = self.fc_logvar(pooled)
        return mu, logvar
