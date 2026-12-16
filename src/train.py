"""Fine-tuning pipeline and CLI for BERT sentiment classification."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.config import TrainConfig
from src.data import (
    create_dataloader,
    describe_label_distribution,
    extract_model_inputs,
    load_csv_sentiment_dataset,
    load_hf_sentiment_dataset,
)
from src.evaluate import evaluate_dataloader
from src.metrics import save_evaluation_artifacts
from src.model import BertSentimentClassifier, load_checkpoint, save_checkpoint


def set_seed(seed: int) -> None:
    """Ensure deterministic random state across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer_and_scheduler(
    model: torch.nn.Module,
    learning_rate: float,
    weight_decay: float,
    total_steps: int,
    warmup_ratio: float,
) -> tuple[AdamW, Any]:
    """Configure AdamW with weight decay decoupling and linear warmup/decay scheduler."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grouped_params = [
        {
            "params": [
                p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(grouped_params, lr=learning_rate)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    return optimizer, scheduler


def train_and_evaluate(config: TrainConfig) -> dict[str, Any]:
    """Run full BERT fine-tuning, checkpoint best model on validation F1, and evaluate on test."""
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Model: {config.model_name}")

    if config.csv_path:
        splits = load_csv_sentiment_dataset(
            csv_path=config.csv_path,
            text_column=config.text_column,
            label_column=config.label_column,
            max_train_samples=config.max_train_samples,
            max_eval_samples=config.max_eval_samples,
            seed=config.seed,
        )
    else:
        splits = load_hf_sentiment_dataset(
            dataset_name=config.dataset_name,
            dataset_config=config.dataset_config or None,
            max_train_samples=config.max_train_samples,
            max_eval_samples=config.max_eval_samples,
            seed=config.seed,
        )

    print(
        f"Dataset sizes -> train: {len(splits.train)}, "
        f"val: {len(splits.validation)}, test: {len(splits.test)}"
    )
    if splits.train.labels is not None:
        print(f"Train label distribution: {describe_label_distribution(splits.train.labels)}")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    train_loader = create_dataloader(
        splits.train,
        tokenizer=tokenizer,
        batch_size=config.batch_size,
        max_length=config.max_length,
        shuffle=True,
        num_workers=config.num_workers,
    )
    val_loader = create_dataloader(
        splits.validation,
        tokenizer=tokenizer,
        batch_size=config.eval_batch_size,
        max_length=config.max_length,
        shuffle=False,
        num_workers=config.num_workers,
    )
    test_loader = create_dataloader(
        splits.test,
        tokenizer=tokenizer,
        batch_size=config.eval_batch_size,
        max_length=config.max_length,
        shuffle=False,
        num_workers=config.num_workers,
    )

    model = BertSentimentClassifier(
        model_name=config.model_name,
        dropout=config.dropout,
        hidden_dim=config.hidden_dim,
    ).to(device)

    total_steps = max(len(train_loader) * config.epochs, 1)
    optimizer, scheduler = build_optimizer_and_scheduler(
        model=model,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        total_steps=total_steps,
        warmup_ratio=config.warmup_ratio,
    )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{config.epochs}")

        for batch in progress:
            optimizer.zero_grad()
            labels = batch["labels"].to(device)
            model_inputs = extract_model_inputs(batch, device)
            outputs = model(**model_inputs, labels=labels)
            loss = outputs["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            progress.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = running_loss / max(len(train_loader), 1)
        val_metrics = evaluate_dataloader(model, val_loader, device=device, desc="Validating")

        epoch_record = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch}/{config.epochs} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            save_checkpoint(
                model=model,
                tokenizer=tokenizer,
                output_dir=output_dir,
                extra_metadata={
                    "max_length": config.max_length,
                    "best_epoch": epoch,
                    "best_val_macro_f1": best_val_f1,
                    "train_config": config.to_dict(),
                },
            )
            save_evaluation_artifacts(val_metrics, output_dir, split_name="validation")

    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Reload best checkpoint for final unbiased test evaluation
    best_model, _, _ = load_checkpoint(output_dir, device=device)
    test_metrics = evaluate_dataloader(best_model, test_loader, device=device, desc="Testing")
    save_evaluation_artifacts(test_metrics, output_dir, split_name="test")

    print("\n=== Final Test Evaluation (Best Checkpoint) ===")
    print(f"Test Loss:          {test_metrics['loss']:.4f}")
    print(f"Test Accuracy:      {test_metrics['accuracy']:.4f}")
    print(f"Test Macro F1:      {test_metrics['macro_f1']:.4f}")
    print(f"Test Weighted F1:   {test_metrics['weighted_f1']:.4f}")
    print("\nClassification Report:")
    print(test_metrics["classification_report"])

    return {
        "history": history,
        "best_val_macro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "output_dir": str(output_dir),
    }


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Fine-tune a BERT model for sentiment analysis.")
    parser.add_argument("--model-name", default="google-bert/bert-base-uncased")
    parser.add_argument("--dataset-name", default="cardiffnlp/tweet_eval")
    parser.add_argument("--dataset-config", default="sentiment")
    parser.add_argument("--csv-path", type=str, default=None)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/bert_sentiment"))
    args = parser.parse_args()

    return TrainConfig(
        model_name=args.model_name,
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        csv_path=args.csv_path,
        text_column=args.text_column,
        label_column=args.label_column,
        max_length=args.max_length,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        epochs=args.epochs,
        dropout=args.dropout,
        hidden_dim=args.hidden_dim,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    train_and_evaluate(parse_args())
