"""Data acquisition, text preprocessing, BERT tokenization, and DataLoader utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from src.config import LABEL2ID, LABEL_NAMES


_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_PATTERN = re.compile(r"@\w+")
_WHITESPACE_PATTERN = re.compile(r"\s+")

_LABEL_ALIASES = {
    **LABEL2ID,
    "neg": LABEL2ID["negative"],
    "neu": LABEL2ID["neutral"],
    "pos": LABEL2ID["positive"],
    "0": 0,
    "1": 1,
    "2": 2,
}


def clean_text(text: Any) -> str:
    """Normalize social/review text while preserving sentiment-bearing punctuation and casing."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    cleaned = str(text).strip()
    cleaned = _URL_PATTERN.sub("http", cleaned)
    cleaned = _MENTION_PATTERN.sub("@user", cleaned)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned)
    return cleaned.strip()


def normalize_label(raw_label: Any) -> int:
    """Map integer or string sentiment labels to canonical IDs (0=negative, 1=neutral, 2=positive)."""
    if isinstance(raw_label, (int, np.integer)) and not isinstance(raw_label, bool):
        label_id = int(raw_label)
        if 0 <= label_id < len(LABEL_NAMES):
            return label_id
        raise ValueError(f"Numeric sentiment label out of range [0, 2]: {raw_label}")

    key = str(raw_label).strip().lower()
    if key in _LABEL_ALIASES:
        return _LABEL_ALIASES[key]
    raise ValueError(
        f"Unrecognized sentiment label {raw_label!r}. Expected one of {LABEL_NAMES} or 0/1/2."
    )


class SentimentDataset(Dataset):
    """PyTorch Dataset storing preprocessed text samples and optional integer sentiment labels."""

    def __init__(self, texts: Sequence[str], labels: Sequence[int] | None = None) -> None:
        if labels is not None and len(texts) != len(labels):
            raise ValueError(f"Mismatched lengths: {len(texts)} texts vs {len(labels)} labels.")
        self.texts = [clean_text(t) for t in texts]
        self.labels = [normalize_label(y) for y in labels] if labels is not None else None

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {"text": self.texts[idx]}
        if self.labels is not None:
            item["label"] = self.labels[idx]
        return item


def tokenize_texts(
    texts: Sequence[str],
    tokenizer: Any,
    max_length: int = 128,
) -> dict[str, torch.Tensor]:
    """Tokenize a batch of texts with [CLS]/[SEP] special tokens, padding, and attention masks."""
    encoded = tokenizer(
        list(texts),
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    return dict(encoded)


def extract_model_inputs(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Move BERT encoder tensor inputs to the target device."""
    return {
        key: val.to(device)
        for key, val in batch.items()
        if key in ("input_ids", "attention_mask", "token_type_ids")
    }


class BertBatchCollator:
    """Collate text samples into BERT-ready tensors with special tokens and attention masks."""

    def __init__(self, tokenizer: Any, max_length: int = 128) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [item["text"] for item in batch]
        encoded = tokenize_texts(texts, self.tokenizer, max_length=self.max_length)
        if "label" in batch[0]:
            encoded["labels"] = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        return encoded


@dataclass
class DatasetSplits:
    """Container for train, validation, and test splits."""

    train: SentimentDataset
    validation: SentimentDataset
    test: SentimentDataset


def _stratified_subsample(
    texts: Sequence[str],
    labels: Sequence[int],
    max_samples: int | None,
    seed: int,
) -> tuple[list[str], list[int]]:
    """Optionally subsample a dataset while preserving class distribution."""
    texts_list = list(texts)
    labels_list = list(labels)
    if max_samples is None or max_samples >= len(texts_list):
        return texts_list, labels_list
    if max_samples < len(LABEL_NAMES):
        raise ValueError(f"max_samples ({max_samples}) must be >= {len(LABEL_NAMES)}.")

    indices = np.arange(len(texts_list))
    selected_idx, _ = train_test_split(
        indices,
        train_size=max_samples,
        stratify=labels_list,
        random_state=seed,
    )
    return [texts_list[i] for i in selected_idx], [labels_list[i] for i in selected_idx]


def load_hf_sentiment_dataset(
    dataset_name: str = "cardiffnlp/tweet_eval",
    dataset_config: str | None = "sentiment",
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
    seed: int = 42,
) -> DatasetSplits:
    """Download and prepare a Hugging Face sentiment dataset with train/validation/test splits."""
    from datasets import load_dataset

    raw = load_dataset(dataset_name, dataset_config) if dataset_config else load_dataset(dataset_name)

    if "validation" not in raw:
        split_data = raw["train"].train_test_split(test_size=0.1, seed=seed, stratify_by_column="label")
        train_raw = split_data["train"]
        val_raw = split_data["test"]
    else:
        train_raw = raw["train"]
        val_raw = raw["validation"]

    test_raw = raw["test"] if "test" in raw else val_raw

    train_texts, train_labels = _stratified_subsample(
        train_raw["text"], train_raw["label"], max_train_samples, seed
    )
    val_texts, val_labels = _stratified_subsample(
        val_raw["text"], val_raw["label"], max_eval_samples, seed
    )
    test_texts, test_labels = _stratified_subsample(
        test_raw["text"], test_raw["label"], max_eval_samples, seed
    )

    return DatasetSplits(
        train=SentimentDataset(train_texts, train_labels),
        validation=SentimentDataset(val_texts, val_labels),
        test=SentimentDataset(test_texts, test_labels),
    )


def load_csv_sentiment_dataset(
    csv_path: str | Path,
    text_column: str = "text",
    label_column: str = "label",
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
    seed: int = 42,
) -> DatasetSplits:
    """Load a local CSV sentiment dataset and create stratified train/validation/test splits."""
    df = pd.read_csv(csv_path)
    if text_column not in df.columns or label_column not in df.columns:
        raise ValueError(
            f"CSV must contain columns {text_column!r} and {label_column!r}. Found: {list(df.columns)}"
        )

    df = df[[text_column, label_column]].dropna()
    texts = [clean_text(t) for t in df[text_column].tolist()]
    labels = [normalize_label(y) for y in df[label_column].tolist()]

    # Filter out empty strings after cleaning
    filtered = [(t, y) for t, y in zip(texts, labels) if t]
    if len(filtered) < 10:
        raise ValueError("CSV dataset has too few non-empty rows to split.")

    f_texts, f_labels = zip(*filtered)
    x_train, x_temp, y_train, y_temp = train_test_split(
        list(f_texts),
        list(f_labels),
        test_size=0.3,
        stratify=list(f_labels),
        random_state=seed,
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.5,
        stratify=y_temp,
        random_state=seed,
    )

    x_train, y_train = _stratified_subsample(x_train, y_train, max_train_samples, seed)
    x_val, y_val = _stratified_subsample(x_val, y_val, max_eval_samples, seed)
    x_test, y_test = _stratified_subsample(x_test, y_test, max_eval_samples, seed)

    return DatasetSplits(
        train=SentimentDataset(x_train, y_train),
        validation=SentimentDataset(x_val, y_val),
        test=SentimentDataset(x_test, y_test),
    )


def create_dataloader(
    dataset: SentimentDataset,
    tokenizer: Any,
    batch_size: int,
    max_length: int = 128,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """Build a PyTorch DataLoader using dynamic BERT batch collation."""
    collator = BertBatchCollator(tokenizer=tokenizer, max_length=max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
    )


def describe_label_distribution(labels: Iterable[int]) -> dict[str, int]:
    """Return counts per canonical sentiment class name."""
    counts = {name: 0 for name in LABEL_NAMES}
    for label_id in labels:
        counts[LABEL_NAMES[int(label_id)]] += 1
    return counts
