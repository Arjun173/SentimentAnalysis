# Sentiment Analysis using BERT

End-to-end 3-class sentiment classification (`negative`, `neutral`, `positive`) built with PyTorch and Hugging Face `transformers`.

## Project Structure

```text
sentimentAnalysis/
├── requirements.txt
├── streamlit_app.py   # Streamlit app (Single Text, Batch CSV, Metrics tabs)
├── .streamlit/
│   └── config.toml    # Streamlit theme configuration
├── src/
│   ├── config.py      # Label mappings and TrainConfig hyperparameters
│   ├── data.py        # HF TweetEval & CSV dataset loading, cleaning, BERT tokenization
│   ├── model.py       # BertSentimentClassifier (pre-trained BERT + classification head)
│   ├── metrics.py     # Accuracy, precision, recall, F1, confusion matrix PNG/JSON
│   ├── train.py       # Fine-tuning loop with AdamW & linear warmup/decay scheduler
│   ├── evaluate.py    # Checkpoint evaluation CLI
│   ├── predict.py     # CLI inference for new social posts or product reviews
│   ├── server.py      # Localhost web server & /api/predict endpoint
│   └── web/
│       └── index.html # Interactive localhost sentiment testing UI
└── tests/             # Pytest suite for data, model, metrics, server, and inference
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Pipeline Overview

1. **Data Acquisition (`src/data.py`)**:
   - Default dataset: `cardiffnlp/tweet_eval` (`sentiment` configuration with `negative`, `neutral`, `positive` classes).
   - Custom datasets: pass `--csv-path path/to/data.csv` with `--text-column` and `--label-column` (supports `0/1/2` or `negative/neutral/positive` labels).
2. **Preprocessing (`src/data.py`)**:
   - Normalizes URLs (`http`), mentions (`@user`), and extra whitespace while preserving sentiment cues.
   - Tokenizes batches with Hugging Face `AutoTokenizer` (`[CLS]` / `[SEP]` special tokens, truncation, dynamic padding, and `attention_mask` generation).
3. **Model Building (`src/model.py`)**:
   - Wraps a pre-trained Hugging Face BERT encoder (`google-bert/bert-base-uncased` by default) in `BertSentimentClassifier` with dropout and linear (or optional 2-layer GELU MLP via `--hidden-dim`) classification layers.
4. **Fine-Tuning (`src/train.py`)**:
   - Uses `AdamW` with decoupled weight decay, linear learning-rate warmup & decay, gradient clipping, and saves the best checkpoint by validation macro F1.
5. **Evaluation (`src/evaluate.py` & `src/metrics.py`)**:
   - Computes accuracy, macro & weighted precision/recall/F1, per-class metrics, and renders a confusion matrix heatmap PNG.

## Usage

### Train on Twitter Sentiment (`cardiffnlp/tweet_eval`)

Full fine-tuning (recommended with GPU):
```powershell
.venv\Scripts\python.exe -m src.train --model-name google-bert/bert-base-uncased --epochs 3 --batch-size 16 --learning-rate 2e-5
```

Quick CPU run (subsampled):
```powershell
.venv\Scripts\python.exe -m src.train --model-name google-bert/bert-base-uncased --epochs 2 --batch-size 16 --learning-rate 2e-5 --max-train-samples 600 --max-eval-samples 300 --output-dir outputs/bert_demo
```

Train on a custom CSV dataset:
```powershell
.venv\Scripts\python.exe -m src.train --csv-path data/reviews.csv --text-column review --label-column sentiment
```

### Evaluate a Saved Checkpoint

```powershell
.venv\Scripts\python.exe -m src.evaluate --checkpoint-dir outputs/bert_demo --split test
```

### Predict Sentiment on New Texts

```powershell
.venv\Scripts\python.exe -m src.predict --checkpoint-dir outputs/bert_demo --text "I absolutely love this new phone!" "Shipping took 3 days, nothing special." "Worst customer support ever."
```

### Run the Localhost Web App (Built-in Server)

```powershell
.venv\Scripts\python.exe -m src.server --checkpoint-dir outputs/bert_demo --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000 in your browser.

### Run the Streamlit App Locally

```powershell
.venv\Scripts\streamlit.exe run streamlit_app.py
```

### Deploy with Streamlit

- **Hugging Face Spaces (recommended — 16 GB free RAM)**:
  1. Create a Space with the **Streamlit** SDK and link or push this repository (pointing Space app file to `streamlit_app.py`).
  2. Upload your fine-tuned checkpoint (`model_weights.pt`, `model_meta.json`, `tokenizer.json`, `tokenizer_config.json`) to a Hugging Face Model repo and set `SENTIMENT_HF_REPO=<username>/<model-repo>` in Space variables (or push the checkpoint directly to the Space using Git LFS).
- **Streamlit Community Cloud**:
  1. Connect `Arjun173/SentimentAnalysis` on https://share.streamlit.io with main file `streamlit_app.py`.
  2. Add `SENTIMENT_HF_REPO = "<username>/<model-repo>"` under App **Secrets** so the app downloads your fine-tuned checkpoint at startup.

## Running Tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```
