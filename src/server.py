"""Localhost HTTP server and interactive UI for testing BERT sentiment predictions."""

from __future__ import annotations

import argparse
import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from src.model import load_checkpoint
from src.predict import predict_texts


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_HTML_PATH = Path(__file__).resolve().parent / "web" / "index.html"


def configure_local_hf_cache() -> None:
    """Default HF_HOME to the project-local .hf_cache directory when present."""
    if "HF_HOME" not in os.environ:
        local_cache = _PROJECT_ROOT / ".hf_cache"
        if local_cache.exists():
            os.environ["HF_HOME"] = str(local_cache)


class SentimentService:
    """Thread-safe wrapper around a loaded BERT checkpoint for HTTP inference."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        device: torch.device,
        max_length: int = 128,
        model_name: str = "google-bert/bert-base-uncased",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        self.model_name = model_name
        self._lock = threading.Lock()

    def predict(self, texts: list[str]) -> list[dict[str, Any]]:
        with self._lock:
            return predict_texts(
                texts=texts,
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device,
                max_length=self.max_length,
            )


def make_handler(service: SentimentService, html_bytes: bytes) -> type[BaseHTTPRequestHandler]:
    """Create a request handler bound to a SentimentService and HTML payload."""

    class SentimentRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if self.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "model": service.model_name,
                        "device": str(service.device),
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/api/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Request body must be valid JSON."})
                return

            texts: list[str]
            if isinstance(payload.get("texts"), list):
                texts = [str(item).strip() for item in payload["texts"] if str(item).strip()]
            elif isinstance(payload.get("text"), str) and payload["text"].strip():
                texts = [payload["text"].strip()]
            else:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Provide a non-empty 'text' string or 'texts' list."},
                )
                return

            if not texts:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Provide at least one non-empty text string."},
                )
                return

            predictions = service.predict(texts)
            self._send_json(
                HTTPStatus.OK,
                {"model": service.model_name, "predictions": predictions},
            )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            print(f"[server] {self.address_string()} - {format % args}")

    return SentimentRequestHandler


def create_server(
    host: str,
    port: int,
    service: SentimentService,
    html_path: Path = _DEFAULT_HTML_PATH,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer ready to serve the UI and prediction API."""
    html_bytes = html_path.read_bytes()
    handler_cls = make_handler(service, html_bytes)
    return ThreadingHTTPServer((host, port), handler_cls)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run localhost BERT sentiment analysis web UI.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("outputs/bert_demo"),
        help="Path to the saved model checkpoint directory.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    configure_local_hf_cache()
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, meta = load_checkpoint(args.checkpoint_dir, device=device)

    service = SentimentService(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=int(meta.get("max_length", 128)),
        model_name=str(meta.get("model_name", "google-bert/bert-base-uncased")),
    )
    server = create_server(args.host, args.port, service)
    print(f"Serving BERT Sentiment Analyzer at http://{args.host}:{args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
