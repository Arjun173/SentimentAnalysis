"""Configuration, label mappings, and hyperparameters for BERT sentiment analysis."""

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Dict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABEL_NAMES = ("negative", "neutral", "positive")
ID2LABEL: Dict[int, str] = {idx: name for idx, name in enumerate(LABEL_NAMES)}
LABEL2ID: Dict[str, int] = {name: idx for idx, name in enumerate(LABEL_NAMES)}


def configure_local_hf_cache() -> Path | None:
    """Default HF_HOME to the project-local .hf_cache directory when present."""
    if "HF_HOME" not in os.environ:
        local_cache = PROJECT_ROOT / ".hf_cache"
        if local_cache.exists():
            os.environ["HF_HOME"] = str(local_cache)
            return local_cache
    return Path(os.environ["HF_HOME"]) if "HF_HOME" in os.environ else None


@dataclass
class TrainConfig:
    """Hyperparameters and paths for training and evaluating the BERT sentiment model."""

    model_name: str = "google-bert/bert-base-uncased"
    dataset_name: str = "cardiffnlp/tweet_eval"
    dataset_config: str = "sentiment"
    csv_path: str | None = None
    text_column: str = "text"
    label_column: str = "label"
    max_length: int = 128
    batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = 3
    dropout: float = 0.3
    hidden_dim: int | None = None
    max_grad_norm: float = 1.0
    seed: int = 42
    max_train_samples: int | None = None
    max_eval_samples: int | None = None
    output_dir: Path = Path("outputs/bert_sentiment")
    num_workers: int = 0

    def to_dict(self) -> dict:
        """Serialize configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        return data
