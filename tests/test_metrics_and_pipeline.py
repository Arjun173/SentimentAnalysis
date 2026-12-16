"""Unit tests for evaluation metrics, confusion matrix output, and inference formatting."""

from __future__ import annotations

import json

import torch
from transformers import BertConfig, BertModel

from src.evaluate import evaluate_dataloader
from src.metrics import compute_classification_metrics, save_evaluation_artifacts
from src.model import BertSentimentClassifier
from src.predict import predict_texts
from tests.test_data import DummyTokenizer
from src.data import SentimentDataset, create_dataloader


def test_compute_classification_metrics_and_save_artifacts(tmp_path) -> None:
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]

    metrics = compute_classification_metrics(y_true, y_pred)
    assert abs(metrics["accuracy"] - (4 / 6)) < 1e-6
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert set(metrics["per_class"].keys()) == {"negative", "neutral", "positive"}
    assert metrics["confusion_matrix"] == [
        [1, 1, 0],
        [0, 2, 0],
        [1, 0, 1],
    ]

    json_path, png_path = save_evaluation_artifacts(metrics, tmp_path, split_name="test")
    assert json_path.exists()
    assert png_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["accuracy"] == metrics["accuracy"]


def test_evaluate_dataloader_and_predict_texts() -> None:
    cfg = BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
    )
    model = BertSentimentClassifier(
        model_name="tiny-local-bert",
        num_labels=3,
        dropout=0.1,
        encoder=BertModel(cfg),
    )
    tokenizer = DummyTokenizer()
    ds = SentimentDataset(["love this!", "meh ok", "hate it"], labels=[2, 1, 0])
    loader = create_dataloader(ds, tokenizer=tokenizer, batch_size=2, max_length=16)

    eval_metrics = evaluate_dataloader(model, loader, device=torch.device("cpu"), desc="Test")
    assert "loss" in eval_metrics
    assert "macro_f1" in eval_metrics

    preds = predict_texts(
        ["Absolutely fantastic experience!"],
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
    )
    assert len(preds) == 1
    assert preds[0]["sentiment"] in {"negative", "neutral", "positive"}
    assert abs(sum(preds[0]["probabilities"].values()) - 1.0) < 1e-2
