"""Streamlit web interface for BERT sentiment classification and deployment."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import streamlit as st
import torch

from src.config import LABEL_NAMES, configure_local_hf_cache
from src.model import load_checkpoint
from src.predict import predict_texts


configure_local_hf_cache()

_SENTIMENT_PALETTE = {
    "positive": ("#195E45", "#E5F3EC"),
    "neutral": ("#7C4F0D", "#FBF0D9"),
    "negative": ("#A63324", "#FCE9E6"),
}


def resolve_checkpoint_dir(
    local_dir: str | Path | None = None,
    hf_repo: str | None = None,
) -> Path:
    """Resolve a local checkpoint directory or download one from Hugging Face Hub."""
    candidate = Path(local_dir or os.environ.get("SENTIMENT_CHECKPOINT_DIR", "outputs/bert_demo"))
    if (candidate / "model_weights.pt").exists() and (candidate / "model_meta.json").exists():
        return candidate

    repo_id = (hf_repo or os.environ.get("SENTIMENT_HF_REPO", "")).strip()
    if repo_id:
        from huggingface_hub import snapshot_download

        downloaded = Path(snapshot_download(repo_id=repo_id))
        if (downloaded / "model_weights.pt").exists() and (downloaded / "model_meta.json").exists():
            return downloaded
        raise FileNotFoundError(
            f"Hugging Face repo {repo_id!r} does not contain model_weights.pt and model_meta.json."
        )

    raise FileNotFoundError(
        f"No trained checkpoint found at {candidate} and SENTIMENT_HF_REPO is not set."
    )


def parse_batch_lines(raw_text: str) -> list[str]:
    """Split multi-line text input into non-empty stripped strings."""
    return [line.strip() for line in raw_text.splitlines() if line.strip()]


def predictions_to_dataframe(predictions: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Convert predict_texts output into a structured DataFrame for display and CSV export."""
    rows = []
    for item in predictions:
        probs = item["probabilities"]
        rows.append(
            {
                "text": item["text"],
                "sentiment": item["sentiment"],
                "confidence": item["confidence"],
                "positive": probs.get("positive", 0.0),
                "neutral": probs.get("neutral", 0.0),
                "negative": probs.get("negative", 0.0),
            }
        )
    return pd.DataFrame(rows)


def _get_secret(key: str) -> str:
    try:
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


@st.cache_resource(show_spinner="Loading BERT model and tokenizer...")
def get_cached_model(checkpoint_path: str) -> tuple[Any, Any, dict[str, Any], str]:
    """Load and cache the BertSentimentClassifier across Streamlit reruns."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, meta = load_checkpoint(checkpoint_path, device=device)
    return model, tokenizer, meta, str(device)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
          .stApp {
            background-color: #F4EFE6;
          }
          .verdict-box {
            padding: 1rem 1.2rem;
            border-radius: 12px;
            border: 1.5px solid;
            margin-bottom: 1rem;
          }
          .verdict-title {
            font-size: 1.35rem;
            font-weight: 700;
            text-transform: capitalize;
            margin: 0;
          }
          .prob-row {
            display: grid;
            grid-template-columns: 90px 1fr 60px;
            gap: 0.75rem;
            align-items: center;
            margin-bottom: 0.55rem;
          }
          .prob-track {
            height: 10px;
            border-radius: 999px;
            background: #E8E1D5;
            overflow: hidden;
          }
          .prob-fill {
            height: 100%;
            border-radius: 999px;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_single_prediction(pred: dict[str, Any]) -> None:
    sentiment = pred["sentiment"]
    fg, bg = _SENTIMENT_PALETTE[sentiment]
    st.markdown(
        f"""
        <div class="verdict-box" style="background:{bg}; border-color:{fg}; color:{fg};">
          <p class="verdict-title">{sentiment} &mdash; {pred['confidence']:.1%} confidence</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for label in ("positive", "neutral", "negative"):
        score = float(pred["probabilities"].get(label, 0.0))
        bar_fg, _ = _SENTIMENT_PALETTE[label]
        st.markdown(
            f"""
            <div class="prob-row">
              <span style="font-weight:600; text-transform:capitalize;">{label}</span>
              <div class="prob-track">
                <div class="prob-fill" style="width:{score * 100:.1f}%; background:{bar_fg};"></div>
              </div>
              <span style="text-align:right; font-variant-numeric:tabular-nums;">{score:.1%}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="BERT Sentiment Analyzer",
        page_icon=":bar_chart:",
        layout="wide",
    )
    _inject_styles()

    st.title("BERT Sentiment Analyzer")
    st.caption(
        "Three-class sentiment classification (`positive`, `neutral`, `negative`) powered by PyTorch and Hugging Face Transformers."
    )

    with st.sidebar:
        st.header("Model Configuration")
        checkpoint_input = st.text_input(
            "Local checkpoint directory",
            value=os.environ.get("SENTIMENT_CHECKPOINT_DIR", "outputs/bert_demo"),
        )
        hf_repo_default = os.environ.get("SENTIMENT_HF_REPO") or _get_secret("SENTIMENT_HF_REPO")
        hf_repo_input = st.text_input(
            "Hugging Face checkpoint repo (for cloud deploy)",
            value=hf_repo_default,
            placeholder="username/bert-sentiment-checkpoint",
        )

    try:
        resolved_dir = resolve_checkpoint_dir(checkpoint_input, hf_repo_input)
        model, tokenizer, meta, device_name = get_cached_model(str(resolved_dir))
    except FileNotFoundError as exc:
        st.warning(str(exc))
        st.info(
            "To run locally, train a checkpoint first:\n\n"
            "```powershell\n"
            ".venv\\Scripts\\python.exe -m src.train --epochs 2 --max-train-samples 400 --max-eval-samples 200 --output-dir outputs/bert_demo\n"
            "```\n\n"
            "For cloud deployment (Streamlit Community Cloud or Hugging Face Spaces), upload your checkpoint files "
            "(`model_weights.pt`, `model_meta.json`, `tokenizer.json`, `tokenizer_config.json`) to a Hugging Face Model repo "
            "and set `SENTIMENT_HF_REPO` in environment variables / Streamlit secrets."
        )
        return

    max_length = int(meta.get("max_length", 128))
    device = torch.device(device_name)

    with st.sidebar:
        st.success(f"Loaded `{meta.get('model_name', 'BERT')}` on `{device_name.upper()}`")
        if "best_val_macro_f1" in meta:
            st.metric("Best Val Macro F1", f"{float(meta['best_val_macro_f1']):.4f}")
        if "best_epoch" in meta:
            st.caption(f"Best checkpoint epoch: {meta['best_epoch']}")

    if "history" not in st.session_state:
        st.session_state["history"] = []

    tab_single, tab_batch, tab_metrics = st.tabs(
        ["Single Text", "Batch Analysis", "Model Metrics"]
    )

    with tab_single:
        samples = {
            "Product praise": "I absolutely love this phone! Battery easily lasts two full days.",
            "Neutral update": "The package arrived on Tuesday afternoon as scheduled.",
            "Critical review": "Terrible build quality and the customer support team never replied.",
            "Mixed feedback": "Great camera in daylight, though low-light shots are a bit soft.",
        }
        cols = st.columns(len(samples))
        for col, (label, sample_text) in zip(cols, samples.items()):
            if col.button(label, use_container_width=True):
                st.session_state["single_input"] = sample_text

        text_value = st.text_area(
            "Enter a social post, comment, or product review",
            key="single_input",
            height=140,
            placeholder="Type text to classify...",
        )
        if st.button("Analyze Sentiment", type="primary"):
            cleaned = text_value.strip()
            if not cleaned:
                st.error("Please enter some text before analyzing.")
            else:
                pred = predict_texts(
                    [cleaned],
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    max_length=max_length,
                )[0]
                st.session_state["last_pred"] = pred
                st.session_state["history"].insert(0, pred)
                st.session_state["history"] = st.session_state["history"][:10]

        if "last_pred" in st.session_state:
            _render_single_prediction(st.session_state["last_pred"])

        if st.session_state["history"]:
            st.subheader("Recent Checks")
            st.dataframe(
                predictions_to_dataframe(st.session_state["history"]),
                use_container_width=True,
                hide_index=True,
            )

    with tab_batch:
        st.write("Analyze multiple lines at once or upload a CSV file.")
        uploaded = st.file_uploader("Upload CSV (optional)", type=["csv"])
        batch_texts: list[str] = []

        if uploaded is not None:
            df_in = pd.read_csv(uploaded)
            if df_in.empty:
                st.warning("Uploaded CSV is empty.")
            else:
                text_col = st.selectbox("Select text column", options=list(df_in.columns))
                batch_texts = [str(v).strip() for v in df_in[text_col].dropna().tolist() if str(v).strip()]
                st.caption(f"Loaded {len(batch_texts)} non-empty rows from `{uploaded.name}`.")
        else:
            raw_batch = st.text_area(
                "Or paste one text per line",
                height=160,
                placeholder="Great quality and fast shipping!\nArrived today.\nStopped working after two days.",
            )
            batch_texts = parse_batch_lines(raw_batch)

        if st.button("Run Batch Prediction", type="primary"):
            if not batch_texts:
                st.error("Provide at least one non-empty text line or CSV row.")
            else:
                with st.spinner(f"Classifying {len(batch_texts)} texts..."):
                    preds = predict_texts(
                        batch_texts,
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        max_length=max_length,
                    )
                df_out = predictions_to_dataframe(preds)
                counts = df_out["sentiment"].value_counts().reindex(LABEL_NAMES, fill_value=0)
                c1, c2, c3 = st.columns(3)
                c1.metric("Positive", int(counts["positive"]))
                c2.metric("Neutral", int(counts["neutral"]))
                c3.metric("Negative", int(counts["negative"]))
                st.dataframe(df_out, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Predictions CSV",
                    data=df_out.to_csv(index=False).encode("utf-8"),
                    file_name="sentiment_predictions.csv",
                    mime="text/csv",
                )

    with tab_metrics:
        metrics_path = resolved_dir / "test_metrics.json"
        cm_path = resolved_dir / "test_confusion_matrix.png"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Test Accuracy", f"{metrics['accuracy']:.4f}")
            m2.metric("Macro Precision", f"{metrics['macro_precision']:.4f}")
            m3.metric("Macro Recall", f"{metrics['macro_recall']:.4f}")
            m4.metric("Macro F1", f"{metrics['macro_f1']:.4f}")

            if "per_class" in metrics:
                per_class_df = pd.DataFrame.from_dict(metrics["per_class"], orient="index")
                st.dataframe(per_class_df, use_container_width=True)
        else:
            st.info("No `test_metrics.json` found in this checkpoint directory.")

        if cm_path.exists():
            st.image(str(cm_path), caption="Test Confusion Matrix", width=520)


if __name__ == "__main__":
    main()
