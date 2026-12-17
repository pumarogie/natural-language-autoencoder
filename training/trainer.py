import os
import math
import json
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

from config import VAEConfig
from model.vae import NLVAE
from .loss import elbo_loss, get_kl_weight, kl_divergence


def _token_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Fraction of non-padding tokens predicted correctly."""
    preds = logits.argmax(dim=-1)   # [B, S]
    mask = labels != -100
    correct = (preds == labels) & mask
    return correct.sum().item() / mask.sum().item() if mask.sum() > 0 else 0.0


class Trainer:
    def __init__(self, model: NLVAE, config: VAEConfig):
        self.model = model
        self.config = config
        self.device = config.get_device()
        self.model.to(self.device)

        # Differential learning rates: pretrained T5 weights train slower.
        # lm_head is weight-tied to the decoder embedding — do NOT include it separately
        # or AdamW will see duplicate parameters and warn/fail.
        pretrained_params = (
            list(model.encoder.t5_encoder.parameters())
            + list(model.decoder.t5_decoder.parameters())
        )
        new_params = (
            list(model.encoder.fc_mu.parameters())
            + list(model.encoder.fc_logvar.parameters())
            + list(model.decoder.latent_proj.parameters())
        )
        self.optimizer = torch.optim.AdamW(
            [
                {"params": pretrained_params, "lr": 5e-5},
                {"params": new_params, "lr": config.learning_rate},
            ],
            weight_decay=0.01,
        )
        self.scheduler = None  # built lazily once total steps are known
        self.global_step = 0
        self.log: list[dict] = []

        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path("outputs").mkdir(exist_ok=True)

    def _build_scheduler(self, total_steps: int):
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=total_steps,
        )

    def _batch_to_device(self, batch: dict) -> dict:
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    def _save_checkpoint(self):
        path = os.path.join(self.config.checkpoint_dir, f"step_{self.global_step}.pt")
        # save RNG states so training is exactly reproducible on resume
        rng_state = {
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
                "global_step": self.global_step,
                "config": self.config,
                "rng_state": rng_state,
            },
            path,
        )

    def _load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.global_step = ckpt["global_step"]
        if ckpt["scheduler_state"] and self.scheduler:
            self.scheduler.load_state_dict(ckpt["scheduler_state"])
        if "rng_state" in ckpt:
            torch.set_rng_state(ckpt["rng_state"]["cpu"].cpu())
            if ckpt["rng_state"]["cuda"] and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng_state"]["cuda"]])

    @torch.no_grad()
    def validate(self, val_loader) -> dict:
        self.model.eval()
        total_loss = total_recon = total_kl = total_acc = 0.0
        n_batches = 0
        for batch in val_loader:
            batch = self._batch_to_device(batch)
            logits, mu, logvar = self.model(**batch)
            loss, recon, kl = elbo_loss(
                logits, batch["labels"], mu, logvar,
                kl_weight=1.0,  # always full KL for validation
                free_bits=self.config.free_bits,
            )
            total_loss += loss.item()
            total_recon += recon
            total_kl += kl
            total_acc += _token_accuracy(logits, batch["labels"])
            n_batches += 1
        self.model.train()
        if not n_batches:
            raise ValueError("validation loader is empty")
        return {
            "val_loss": total_loss / n_batches,
            "val_recon": total_recon / n_batches,
            "val_kl": total_kl / n_batches,
            "val_perplexity": math.exp(min(total_recon / n_batches, 100)),
            "val_token_acc": total_acc / n_batches,
        }

    def train(self, train_loader, val_loader, patience: int = 3):
        """
        patience: epochs without val_loss improvement before stopping early.
        Set patience=0 to disable early stopping.
        """
        steps_per_epoch = len(train_loader)
        total_steps = min(steps_per_epoch * self.config.num_epochs, self.config.max_steps)
        if total_steps <= 0:
            raise ValueError("training requires at least one step")
        self._build_scheduler(total_steps)

        self.model.train()
        print(f"Training on {self.device} | {total_steps} steps | {self.config.num_epochs} epochs")

        best_val_loss = float("inf")
        patience_counter = 0
        best_ckpt_path = None

        for epoch in range(self.config.num_epochs):
            if self.global_step >= self.config.max_steps:
                break
            epoch_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)
            for batch in epoch_bar:
                if self.global_step >= self.config.max_steps:
                    break

                batch = self._batch_to_device(batch)
                self.optimizer.zero_grad()

                logits, mu, logvar = self.model(**batch)
                kl_weight = get_kl_weight(self.global_step, self.config)
                loss, recon, kl = elbo_loss(
                    logits, batch["labels"], mu, logvar,
                    kl_weight=kl_weight,
                    free_bits=self.config.free_bits,
                )
                loss.backward()
                clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                self.optimizer.step()
                self.scheduler.step()
                self.global_step += 1

                epoch_bar.set_postfix(
                    loss=f"{loss.item():.3f}",
                    recon=f"{recon:.3f}",
                    kl=f"{kl:.3f}",
                    β=f"{kl_weight:.3f}",
                )

                if self.global_step % self.config.log_every_n_steps == 0:
                    # Measure raw KL before the free-bits floor, already averaged over dimensions.
                    with torch.no_grad():
                        kl_per_dim = kl_divergence(mu, logvar, free_bits=0.0).item()
                    entry = {
                        "step": self.global_step,
                        "loss": loss.item(),
                        "recon": recon,
                        "kl": kl,
                        "kl_per_dim": kl_per_dim,
                        "kl_weight": kl_weight,
                        "lr": self.optimizer.param_groups[0]["lr"],
                    }
                    self.log.append(entry)
                    print(
                        f"  step {self.global_step:>6} | loss {loss.item():.4f} | "
                        f"recon {recon:.4f} | kl {kl:.4f} | kl/dim {kl_per_dim:.4f} | β {kl_weight:.3f}"
                    )
                    if kl_per_dim < 0.1 and self.global_step > self.config.kl_annealing_end:
                        print("  WARNING: kl_per_dim < 0.1 after warmup — possible posterior collapse!")

                if self.global_step % self.config.save_every_n_steps == 0:
                    self._save_checkpoint()

            # End-of-epoch validation
            val_metrics = self.validate(val_loader)
            print(
                f"Epoch {epoch+1} | val_loss {val_metrics['val_loss']:.4f} | "
                f"val_ppl {val_metrics['val_perplexity']:.2f} | "
                f"val_kl {val_metrics['val_kl']:.4f} | "
                f"val_tok_acc {val_metrics['val_token_acc']:.3f}"
            )

            # early stopping
            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                patience_counter = 0
                best_ckpt_path = os.path.join(
                    self.config.checkpoint_dir, f"best_epoch_{epoch+1}.pt"
                )
                self._save_checkpoint()
                # rename to best
                os.replace(
                    os.path.join(self.config.checkpoint_dir, f"step_{self.global_step}.pt"),
                    best_ckpt_path,
                )
                print(f"  New best val_loss={best_val_loss:.4f} → saved {best_ckpt_path}")
            elif patience > 0:
                patience_counter += 1
                print(f"  No improvement ({patience_counter}/{patience})")
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch+1}. Best checkpoint: {best_ckpt_path}")
                    break

        # Final checkpoint + log dump
        self._save_checkpoint()
        with open("outputs/training_log.json", "w") as f:
            json.dump(self.log, f, indent=2)
        print("Training complete.")
