"""Unit tests for BertSentimentClassifier architecture and forward pass."""

from __future__ import annotations

import torch
from transformers import BertConfig, BertModel

from src.model import BertSentimentClassifier


def _tiny_bert_encoder() -> BertModel:
    cfg = BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
    )
    return BertModel(cfg)


def test_bert_sentiment_classifier_linear_head_shapes_and_loss() -> None:
    model = BertSentimentClassifier(
        model_name="tiny-local-bert",
        num_labels=3,
        dropout=0.1,
        encoder=_tiny_bert_encoder(),
    )
    input_ids = torch.tensor([[101, 12, 15, 102], [101, 22, 102, 0]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.long)
    labels = torch.tensor([2, 0], dtype=torch.long)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    assert outputs["logits"].shape == (2, 3)
    assert outputs["loss"].ndim == 0
    assert outputs["loss"].item() > 0.0


def test_bert_sentiment_classifier_mlp_head_and_inference_without_labels() -> None:
    model = BertSentimentClassifier(
        model_name="tiny-local-bert",
        num_labels=3,
        dropout=0.2,
        hidden_dim=16,
        encoder=_tiny_bert_encoder(),
    )
    input_ids = torch.tensor([[101, 14, 18, 102]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 1]], dtype=torch.long)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    assert "loss" not in outputs
    assert outputs["logits"].shape == (1, 3)
