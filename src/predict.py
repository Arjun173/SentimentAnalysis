"""Inference utilities and CLI for classifying sentiment of new text inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from src.config import ID2LABEL, LABEL_NAMES
from src.data import clean_text, extract_model_inputs, tokenize_texts
from src.model import load_checkpoint


def predict_texts(
    texts: Sequence[str],
    model: torch.nn.Module,
    tokenizer: Any,
    device: torch.device,
    max_length: int = 128,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Predict sentiment labels and class probabilities for a sequence of raw text strings."""
    model.eval()
    cleaned = [clean_text(t) for t in texts]
    results: list[dict[str, Any]] = []

    with torch.no_grad():
        for start in range(0, len(cleaned), batch_size):
            batch_texts = cleaned[start : start + batch_size]
            orig_texts = texts[start : start + batch_size]
            encoded = tokenize_texts(batch_texts, tokenizer, max_length=max_length)
            model_inputs = extract_model_inputs(encoded, device)
            logits = model(**model_inputs)["logits"]
            probs = F.softmax(logits, dim=-1).cpu().tolist()

            for text_orig, prob_vec in zip(orig_texts, probs):
                pred_id = max(range(len(prob_vec)), key=lambda i: prob_vec[i])
                results.append(
                    {
                        "text": text_orig,
                        "sentiment": ID2LABEL[pred_id],
                        "confidence": round(prob_vec[pred_id], 4),
                        "probabilities": {
                            LABEL_NAMES[i]: round(prob_vec[i], 4) for i in range(len(LABEL_NAMES))
                        },
                    }
                )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict sentiment using a fine-tuned BERT model.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("outputs/bert_sentiment"),
        help="Path to the saved model checkpoint directory.",
    )
    parser.add_argument(
        "--text",
        nargs="+",
        required=True,
        help="One or more texts to classify.",
    )
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--json", action="store_true", help="Output predictions as JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, meta = load_checkpoint(args.checkpoint_dir, device=device)
    max_length = int(meta.get("max_length", args.max_length))

    predictions = predict_texts(
        texts=args.text,
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=max_length,
    )

    if args.json:
        print(json.dumps(predictions, indent=2))
        return

    for item in predictions:
        probs_str = ", ".join(f"{k}: {v:.2%}" for k, v in item["probabilities"].items())
        print(f"[{item['sentiment'].upper()} ({item['confidence']:.2%})] {item['text']}")
        print(f"    Probabilities -> {probs_str}")


if __name__ == "__main__":
    main()
