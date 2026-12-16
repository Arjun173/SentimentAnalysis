"""Unit tests for the localhost HTTP sentiment prediction server."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest
import torch
from transformers import BertConfig, BertModel

from src.model import BertSentimentClassifier
from src.server import SentimentService, create_server
from tests.test_data import DummyTokenizer


@pytest.fixture()
def running_server():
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
    service = SentimentService(
        model=model,
        tokenizer=DummyTokenizer(),
        device=torch.device("cpu"),
        max_length=32,
        model_name="tiny-local-bert",
    )
    server = create_server("127.0.0.1", 0, service)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def test_server_serves_ui_and_health(running_server: str) -> None:
    with _DIRECT_OPENER.open(f"{running_server}/") as resp:
        assert resp.status == 200
        html = resp.read().decode("utf-8")
        assert "BERT Sentiment Analyzer" in html

    with _DIRECT_OPENER.open(f"{running_server}/health") as resp:
        assert resp.status == 200
        payload = json.loads(resp.read().decode("utf-8"))
        assert payload["status"] == "ok"
        assert payload["model"] == "tiny-local-bert"


def test_server_predict_and_validation_error(running_server: str) -> None:
    req = urllib.request.Request(
        f"{running_server}/api/predict",
        data=json.dumps({"text": "Great product!"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _DIRECT_OPENER.open(req) as resp:
        assert resp.status == 200
        body = json.loads(resp.read().decode("utf-8"))
        assert len(body["predictions"]) == 1
        assert body["predictions"][0]["sentiment"] in {"negative", "neutral", "positive"}

    bad_req = urllib.request.Request(
        f"{running_server}/api/predict",
        data=json.dumps({"text": "   "}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _DIRECT_OPENER.open(bad_req)
    assert exc_info.value.code == 400
