"""Unit tests for Streamlit helper utilities and checkpoint resolution."""

from __future__ import annotations

import pytest

from streamlit_app import (
    parse_batch_lines,
    predictions_to_dataframe,
    resolve_checkpoint_dir,
)


def test_parse_batch_lines_strips_and_filters_empty() -> None:
    raw = "  First line \n\n  \nSecond line\n"
    assert parse_batch_lines(raw) == ["First line", "Second line"]


def test_predictions_to_dataframe_columns_and_values() -> None:
    sample = [
        {
            "text": "Awesome!",
            "sentiment": "positive",
            "confidence": 0.91,
            "probabilities": {"negative": 0.03, "neutral": 0.06, "positive": 0.91},
        }
    ]
    df = predictions_to_dataframe(sample)
    assert list(df.columns) == ["text", "sentiment", "confidence", "positive", "neutral", "negative"]
    assert df.iloc[0]["sentiment"] == "positive"
    assert df.iloc[0]["positive"] == pytest.approx(0.91)


def test_resolve_checkpoint_dir_local_and_missing(tmp_path) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "model_weights.pt").write_bytes(b"stub")
    (ckpt / "model_meta.json").write_text("{}", encoding="utf-8")

    assert resolve_checkpoint_dir(ckpt) == ckpt

    with pytest.raises(FileNotFoundError):
        resolve_checkpoint_dir(tmp_path / "missing", hf_repo="")
