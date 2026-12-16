"""Pre-trained BERT encoder with custom classification layers for sentiment analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.config import ID2LABEL, LABEL2ID, LABEL_NAMES


class BertSentimentClassifier(nn.Module):
    """BERT encoder topped with dropout and linear/MLP classification layers."""

    def __init__(
        self,
        model_name: str,
        num_labels: int = len(LABEL_NAMES),
        dropout: float = 0.3,
        hidden_dim: int | None = None,
        encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_labels = num_labels
        self.dropout_rate = dropout
        self.hidden_dim = hidden_dim

        if encoder is not None:
            self.encoder = encoder
            encoder_hidden_size = encoder.config.hidden_size
        else:
            hf_config = AutoConfig.from_pretrained(model_name)
            self.encoder = AutoModel.from_pretrained(model_name, config=hf_config)
            encoder_hidden_size = hf_config.hidden_size

        self.classifier = self._build_classifier_head(encoder_hidden_size, num_labels, dropout, hidden_dim)
        self.loss_fn = nn.CrossEntropyLoss()

    @staticmethod
    def _build_classifier_head(
        input_dim: int,
        num_labels: int,
        dropout: float,
        hidden_dim: int | None,
    ) -> nn.Module:
        if hidden_dim is not None and hidden_dim > 0:
            return nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_labels),
            )
        return nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_dim, num_labels),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run BERT forward pass and classification head, optionally computing CrossEntropyLoss."""
        encoder_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None and "token_type_ids" in self.encoder.forward.__code__.co_varnames:
            encoder_kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**encoder_kwargs)
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            # DistilBERT and some encoders omit pooler_output; fall back to [CLS] hidden state.
            pooled = outputs.last_hidden_state[:, 0, :]

        logits = self.classifier(pooled)
        result: dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            result["loss"] = self.loss_fn(logits, labels)
        return result


def save_checkpoint(
    model: BertSentimentClassifier,
    tokenizer: Any,
    output_dir: str | Path,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist model weights, head metadata, and tokenizer to disk."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), target / "model_weights.pt")
    tokenizer.save_pretrained(target)

    meta = {
        "model_name": model.model_name,
        "num_labels": model.num_labels,
        "dropout": model.dropout_rate,
        "hidden_dim": model.hidden_dim,
        "id2label": ID2LABEL,
        "label2id": LABEL2ID,
    }
    if extra_metadata:
        meta.update(extra_metadata)

    (target / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return target


def load_checkpoint(
    checkpoint_dir: str | Path,
    device: torch.device | None = None,
) -> tuple[BertSentimentClassifier, Any, dict[str, Any]]:
    """Restore a trained BertSentimentClassifier and its tokenizer from disk."""
    source = Path(checkpoint_dir)
    meta = json.loads((source / "model_meta.json").read_text(encoding="utf-8"))
    resolved_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(source)
    model = BertSentimentClassifier(
        model_name=meta["model_name"],
        num_labels=meta["num_labels"],
        dropout=meta["dropout"],
        hidden_dim=meta.get("hidden_dim"),
    )
    state_dict = torch.load(source / "model_weights.pt", map_location=resolved_device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(resolved_device)
    model.eval()
    return model, tokenizer, meta
