"""Evaluation runner and CLI for trained BERT sentiment models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data import (
    create_dataloader,
    extract_model_inputs,
    load_csv_sentiment_dataset,
    load_hf_sentiment_dataset,
)
from src.metrics import compute_classification_metrics, save_evaluation_artifacts
from src.model import load_checkpoint


def evaluate_dataloader(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    desc: str = "Evaluating",
) -> dict[str, Any]:
    """Run inference over a labeled DataLoader and return loss plus classification metrics."""
    model.eval()
    total_loss = 0.0
    total_batches = 0
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=desc, leave=False):
            labels = batch["labels"].to(device)
            model_inputs = extract_model_inputs(batch, device)
            outputs = model(**model_inputs, labels=labels)
            total_loss += float(outputs["loss"].item())
            total_batches += 1

            preds = torch.argmax(outputs["logits"], dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    metrics = compute_classification_metrics(all_labels, all_preds)
    metrics["loss"] = total_loss / max(total_batches, 1)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained BERT sentiment classifier.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("outputs/bert_sentiment"),
        help="Directory containing saved model_weights.pt, model_meta.json, and tokenizer.",
    )
    parser.add_argument("--dataset-name", default="cardiffnlp/tweet_eval")
    parser.add_argument("--dataset-config", default="sentiment")
    parser.add_argument("--csv-path", type=str, default=None)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, meta = load_checkpoint(args.checkpoint_dir, device=device)
    max_length = int(meta.get("max_length", args.max_length))

    if args.csv_path:
        splits = load_csv_sentiment_dataset(
            args.csv_path,
            text_column=args.text_column,
            label_column=args.label_column,
            max_eval_samples=args.max_eval_samples,
            seed=args.seed,
        )
    else:
        splits = load_hf_sentiment_dataset(
            dataset_name=args.dataset_name,
            dataset_config=args.dataset_config or None,
            max_eval_samples=args.max_eval_samples,
            seed=args.seed,
        )

    dataset = getattr(splits, args.split)
    dataloader = create_dataloader(
        dataset,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_length=max_length,
        shuffle=False,
    )

    metrics = evaluate_dataloader(model, dataloader, device=device, desc=f"Evaluating ({args.split})")
    out_dir = args.output_dir or args.checkpoint_dir
    metrics_path, cm_path = save_evaluation_artifacts(metrics, out_dir, split_name=args.split)

    print(f"\n=== Evaluation Results ({args.split}) ===")
    print(f"Loss:               {metrics['loss']:.4f}")
    print(f"Accuracy:           {metrics['accuracy']:.4f}")
    print(f"Macro Precision:    {metrics['macro_precision']:.4f}")
    print(f"Macro Recall:       {metrics['macro_recall']:.4f}")
    print(f"Macro F1:           {metrics['macro_f1']:.4f}")
    print(f"Weighted F1:        {metrics['weighted_f1']:.4f}")
    print("\nClassification Report:")
    print(metrics["classification_report"])
    print(f"Saved metrics to:   {metrics_path}")
    print(f"Saved confusion matrix to: {cm_path}")


if __name__ == "__main__":
    main()
