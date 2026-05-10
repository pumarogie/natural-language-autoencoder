from dataclasses import dataclass, field
import torch


@dataclass
class VAEConfig:
    # Model
    model_name: str = "google-t5/t5-small"
    latent_dim: int = 128
    max_length: int = 64

    # Training
    batch_size: int = 32
    learning_rate: float = 3e-4
    num_epochs: int = 20
    warmup_steps: int = 500
    max_steps: int = 50000
    grad_clip: float = 1.0

    # KL annealing
    kl_annealing_start: int = 0
    kl_annealing_end: int = 10000
    kl_weight_max: float = 1.0
    free_bits: float = 0.5  # min nats per latent dim — prevents posterior collapse

    # Data
    dataset_name: str = "wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    num_workers: int = 0  # set to 4 on GPU machines

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every_n_steps: int = 1000
    log_every_n_steps: int = 100

    # Device
    device: str = "auto"

    def get_device(self) -> torch.device:
        if self.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.device)
