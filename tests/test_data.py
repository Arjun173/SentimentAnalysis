"""Unit tests for data cleaning, label normalization, CSV splitting, and BERT batch collation."""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from src.data import (
    BertBatchCollator,
    SentimentDataset,
    clean_text,
    create_dataloader,
    describe_label_distribution,
    load_csv_sentiment_dataset,
    normalize_label,
)


class DummyTokenizer:
    """Minimal deterministic tokenizer mimicking HuggingFace tokenizer output for tests."""

    def __call__(
        self,
        texts,
        add_special_tokens=True,
        truncation=True,
        max_length=128,
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    ):
        token_lists = []
        for text in texts:
            words = text.split()[: max_length - 2]
            ids = [101] + [min(len(w) + 10, 95) for w in words] + [102]
            token_lists.append(ids)

        pad_len = max(len(x) for x in token_lists)
        input_ids = []
        attention_mask = []
        token_type_ids = []
        for seq in token_lists:
            pad_count = pad_len - len(seq)
            input_ids.append(seq + [0] * pad_count)
            attention_mask.append([1] * len(seq) + [0] * pad_count)
            token_type_ids.append([0] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "token_type_ids": torch.tensor(token_type_ids, dtype=torch.long),
        }


def test_clean_text_normalizes_urls_mentions_and_whitespace() -> None:
    raw = "  @alice check https://example.com/deal   NOW!!  "
    assert clean_text(raw) == "@user check http NOW!!"
    assert clean_text(None) == ""


def test_normalize_label_supports_ints_and_strings() -> None:
    assert normalize_label(0) == 0
    assert normalize_label("negative") == 0
    assert normalize_label("NEU") == 1
    assert normalize_label("Positive") == 2
    assert normalize_label("2") == 2

    with pytest.raises(ValueError):
        normalize_label("unknown")
    with pytest.raises(ValueError):
        normalize_label(5)


def test_collator_and_dataloader_produce_bert_tensors() -> None:
    ds = SentimentDataset(["Great product!", "Terrible service yesterday"], labels=[2, 0])
    loader = create_dataloader(ds, tokenizer=DummyTokenizer(), batch_size=2, max_length=16)
    batch = next(iter(loader))

    assert set(batch.keys()) >= {"input_ids", "attention_mask", "labels"}
    assert batch["input_ids"].shape[0] == 2
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    assert batch["labels"].tolist() == [2, 0]
    # Verify [CLS]=101 and [SEP]=102 special tokens
    assert batch["input_ids"][0, 0].item() == 101
    assert 102 in batch["input_ids"][0].tolist()


def test_load_csv_sentiment_dataset_stratified_splits(tmp_path) -> None:
    rows = []
    for i in range(10):
        rows.append({"text": f"bad item {i}", "label": "negative"})
        rows.append({"text": f"okay item {i}", "label": "neutral"})
        rows.append({"text": f"awesome item {i}", "label": "positive"})
    csv_file = tmp_path / "reviews.csv"
    pd.DataFrame(rows).to_csv(csv_file, index=False)

    splits = load_csv_sentiment_dataset(csv_file, seed=42)
    assert len(splits.train) == 21
    assert len(splits.validation) == 4
    assert len(splits.test) == 5

    dist = describe_label_distribution(splits.train.labels)
    assert dist == {"negative": 7, "neutral": 7, "positive": 7}
