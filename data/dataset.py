import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import T5Tokenizer
from config import VAEConfig


def _filter_text(example: dict) -> bool:
    text = example["text"].strip()
    # drop empty lines and section headers like "= Title ="
    if not text or text.startswith("="):
        return False
    # use char length instead of whitespace split — handles CJK / non-ASCII correctly
    return len(text) >= 20


def _preprocess(examples: dict, tokenizer: T5Tokenizer, max_length: int) -> dict:
    texts = [t.strip() for t in examples["text"]]
    enc = tokenizer(
        texts,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    # For T5 autoencoder: labels = input_ids (reconstruct input)
    # -100 at padding positions so CE loss ignores them
    labels = enc["input_ids"].clone()
    labels[labels == tokenizer.pad_token_id] = -100

    # T5 decoder input: shift right (prepend pad token, drop last)
    decoder_input_ids = _shift_right(enc["input_ids"], tokenizer.pad_token_id)

    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "decoder_input_ids": decoder_input_ids,
        "labels": labels,
    }


def _shift_right(input_ids: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    shifted = input_ids.new_zeros(input_ids.shape)
    shifted[:, 1:] = input_ids[:, :-1].clone()
    shifted[:, 0] = pad_token_id  # T5 uses pad as decoder start token
    return shifted


class WikiTextVAEDataset(Dataset):
    def __init__(self, split: str, tokenizer: T5Tokenizer, config: VAEConfig):
        raw = load_dataset(config.dataset_name, config.dataset_config, split=split)
        filtered = raw.filter(_filter_text)
        self.data = filtered.map(
            lambda ex: _preprocess(ex, tokenizer, config.max_length),
            batched=True,
            batch_size=1000,
            remove_columns=["text"],
        )
        self.data.set_format(type="torch")
        # drop any sequences that tokenized to all-padding (edge case from very short / punctuation-only text)
        self.data = self.data.filter(
            lambda ex: int(ex["attention_mask"].sum()) >= 2
        )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        return {k: self.data[idx][k] for k in self.data.column_names}


def get_dataloaders(config: VAEConfig):
    tokenizer = T5Tokenizer.from_pretrained(config.model_name)
    train_ds = WikiTextVAEDataset("train", tokenizer, config)
    val_ds = WikiTextVAEDataset("validation", tokenizer, config)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.get_device().type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.get_device().type == "cuda",
    )
    return train_loader, val_loader, tokenizer
