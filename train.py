"""Entry point for training the NL-VAE."""

import argparse
from config import VAEConfig
from model.vae import NLVAE
from data.dataset import get_dataloaders
from training.trainer import Trainer


def parse_args():
    p = argparse.ArgumentParser(description="Train NL-VAE on WikiText-2")
    p.add_argument("--model_name", default="google-t5/t5-small")
    p.add_argument("--latent_dim", type=int, default=128)
    p.add_argument("--max_length", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_epochs", type=int, default=20)
    p.add_argument("--max_steps", type=int, default=50000)
    p.add_argument("--kl_annealing_end", type=int, default=10000)
    p.add_argument("--free_bits", type=float, default=0.5)
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    return p.parse_args()


def main():
    args = parse_args()
    config = VAEConfig(
        model_name=args.model_name,
        latent_dim=args.latent_dim,
        max_length=args.max_length,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        max_steps=args.max_steps,
        kl_annealing_end=args.kl_annealing_end,
        free_bits=args.free_bits,
        device=args.device,
    )

    print(f"Device: {config.get_device()}")
    print(f"Config: latent_dim={config.latent_dim}, max_length={config.max_length}, "
          f"batch_size={config.batch_size}")

    print("Loading data...")
    train_loader, val_loader, tokenizer = get_dataloaders(config)
    print(f"  train batches: {len(train_loader)} | val batches: {len(val_loader)}")

    print("Building model...")
    model = NLVAE(config)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Total params: {n_params:.1f}M")

    trainer = Trainer(model, config)
    if args.resume:
        trainer._load_checkpoint(args.resume)
        print(f"Resumed from {args.resume} at step {trainer.global_step}")

    trainer.train(train_loader, val_loader)


if __name__ == "__main__":
    main()
